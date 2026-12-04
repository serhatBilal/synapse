"""Greedy decoding: the model's actual output, as recorded in experiences.

* ``MLPModel`` predicts all target positions at once from the prompt; its output is the
  per-position argmax.
* ``TransformerLM`` decodes autoregressively from ``prompt + SEP``.

Outputs are cut after the first ``EOS`` (kept), or at ``max_new`` tokens. ``confidence`` is
the product of the chosen tokens' softmax probabilities: the model's own, uncalibrated
probability of its output.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from synapse.neural.models import MLPModel, SequenceModel, TransformerLM
from synapse.tasks.data import Example, collate
from synapse.tasks.vocab import EOS, SEP


@dataclass(frozen=True)
class Decoded:
    tokens: tuple[int, ...]
    confidence: float


def _cut(tokens: list[int], logp: list[float]) -> Decoded:
    if EOS in tokens:
        end = tokens.index(EOS) + 1
        tokens, logp = tokens[:end], logp[:end]
    return Decoded(tuple(tokens), float(torch.tensor(logp, dtype=torch.float64).sum().exp()))


@torch.no_grad()
def greedy_decode(
    model: SequenceModel,
    prompts: Sequence[tuple[int, ...]],
    max_new: int,
    device: torch.device,
    batch_size: int = 256,
) -> list[Decoded]:
    was_training = model.training
    model.eval()
    try:
        if isinstance(model, TransformerLM):
            return _decode_transformer(model, prompts, max_new, device, batch_size)
        if isinstance(model, MLPModel):
            return _decode_mlp(model, prompts, max_new, device, batch_size)
        raise TypeError(f"no decoder for {type(model).__name__}")
    finally:
        model.train(was_training)


def _decode_mlp(
    model: MLPModel,
    prompts: Sequence[tuple[int, ...]],
    max_new: int,
    device: torch.device,
    batch_size: int,
) -> list[Decoded]:
    out: list[Decoded] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        # The MLP ignores target values; a dummy target only fixes the number of positions.
        batch = collate([Example("", p, (EOS,) * max_new) for p in chunk]).to(device)
        logp = model.target_logits(batch).float().log_softmax(-1)
        best = logp.max(-1)
        for toks, lp in zip(best.indices.tolist(), best.values.tolist(), strict=True):
            out.append(_cut(toks, lp))
    return out


def _decode_transformer(
    model: TransformerLM,
    prompts: Sequence[tuple[int, ...]],
    max_new: int,
    device: torch.device,
    batch_size: int,
) -> list[Decoded]:
    results: dict[int, Decoded] = {}
    by_len: dict[int, list[int]] = defaultdict(list)  # equal lengths: no padding needed
    for idx, p in enumerate(prompts):
        by_len[len(p)].append(idx)
    for length, indices in sorted(by_len.items()):
        model.check_fits(length, max_new)
        for i in range(0, len(indices), batch_size):
            chunk = indices[i : i + batch_size]
            seq = torch.tensor([[*prompts[j], SEP] for j in chunk], device=device)
            tokens: list[torch.Tensor] = []
            logps: list[torch.Tensor] = []
            done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            for step in range(max_new):
                logp = model.head(model.hidden_states(seq)[:, -1]).float().log_softmax(-1)
                lp, nxt = logp.max(-1)
                tokens.append(nxt)
                logps.append(lp)
                done |= nxt == EOS
                if bool(done.all()):
                    break
                if step < max_new - 1:
                    seq = torch.cat([seq, nxt[:, None]], dim=1)
            toks = torch.stack(tokens, 1).tolist()
            lps = torch.stack(logps, 1).tolist()
            for j, t, lp_row in zip(chunk, toks, lps, strict=True):
                results[j] = _cut(t, lp_row)
    return [results[i] for i in range(len(prompts))]
