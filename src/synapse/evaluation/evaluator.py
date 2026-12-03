"""Model evaluation on frozen example sets.

Independence: this module imports no training code and trusts no self-reported numbers. It
calls only ``model.target_logits`` on examples it batches itself, and compares the predictions
with ground-truth targets.

Metrics per (task, split):

* ``exact_match``: every target token, including EOS, correct (primary metric; equals
  greedy-decoding accuracy, see ``synapse.neural.models``).
* ``token_acc``: fraction of correct target tokens.
* ``nll``: mean negative log-likelihood per target token.
* ``ece``: expected calibration error of the per-token top-1 confidence (15 equal-width bins).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Protocol

import torch
import torch.nn.functional as F

from synapse.tasks.data import Batch, Example, collate, dataset_digest


class _HasTargetLogits(Protocol):
    training: bool

    def target_logits(self, batch: Batch) -> torch.Tensor: ...
    def train(self, mode: bool = True) -> object: ...


@dataclass(frozen=True)
class EvalResult:
    exact_match: float
    token_acc: float
    nll: float
    ece: float
    n: int

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


class EvalSet:
    """A named, frozen set of examples, pre-batched once on the target device."""

    def __init__(
        self,
        name: str,
        examples: Sequence[Example],
        device: torch.device,
        batch_size: int = 512,
    ) -> None:
        if not examples:
            raise ValueError(f"eval set {name!r} is empty")
        self.name = name
        self.examples = list(examples)
        self.digest = dataset_digest(self.examples)
        self.batches = [
            collate(self.examples[i : i + batch_size]).to(device)
            for i in range(0, len(self.examples), batch_size)
        ]

    def __len__(self) -> int:
        return len(self.examples)


def expected_calibration_error(
    conf: torch.Tensor, correct: torch.Tensor, n_bins: int = 15
) -> float:
    """ECE = sum_b |B_b|/N * |acc(B_b) - conf(B_b)| over equal-width confidence bins."""
    conf, correct = conf.float().flatten(), correct.float().flatten()
    if conf.numel() == 0:
        return float("nan")
    bins = torch.clamp((conf * n_bins).long(), max=n_bins - 1)
    ece = torch.zeros((), dtype=torch.float64)
    for b in range(n_bins):
        sel = bins == b
        if sel.any():
            ece += sel.sum() / conf.numel() * (correct[sel].mean() - conf[sel].mean()).abs()
    return float(ece)


@torch.no_grad()
def evaluate(model: _HasTargetLogits, eval_set: EvalSet) -> EvalResult:
    was_training = model.training
    model.train(False)
    exact = tokens_correct = tokens = 0
    nll_sum = 0.0
    confs: list[torch.Tensor] = []
    hits: list[torch.Tensor] = []
    try:
        for batch in eval_set.batches:
            logits = model.target_logits(batch).float()
            logp = F.log_softmax(logits, dim=-1)
            pred = logits.argmax(-1)
            mask = batch.target_mask
            correct = (pred == batch.target) & mask
            exact += int((correct | ~mask).all(dim=1).sum())
            tokens_correct += int(correct.sum())
            tokens += int(mask.sum())
            nll_sum += float(-logp.gather(-1, batch.target.unsqueeze(-1)).squeeze(-1)[mask].sum())
            confs.append(logp.max(-1).values.exp()[mask].cpu())
            hits.append(correct[mask].cpu())
    finally:
        model.train(was_training)
    return EvalResult(
        exact_match=exact / len(eval_set),
        token_acc=tokens_correct / tokens,
        nll=nll_sum / tokens,
        ece=expected_calibration_error(torch.cat(confs), torch.cat(hits)),
        n=len(eval_set),
    )


def evaluate_many(model: _HasTargetLogits, sets: Sequence[EvalSet]) -> dict[str, EvalResult]:
    return {s.name: evaluate(model, s) for s in sets}
