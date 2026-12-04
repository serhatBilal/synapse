"""Controlled adaptation: LoRA training on a frozen base model.

"Controlled" means the procedure is bounded and checked, not just run:

* only adapter parameters are trainable (asserted before the first step);
* **memory preflight**: one forward/backward pass on the longest batch of the training data
  runs before training, and training is refused if its peak exceeds the memory budget
  (spec rule: never start expensive training without checking memory);
* fixed step budget, seeded data order, recorded loss curve;
* the base weights are hashed before and after training and must be bit-identical;
* the loss is computed on completion tokens only (the prompt is context, not a target).

Training data comes from a caller-supplied sampler, which is responsible for drawing only
train-split examples; this module never sees task splits.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from pydantic import Field

from synapse.core.config import StrictModel
from synapse.foundation.engine import FoundationModel
from synapse.foundation.lora import lora_parameters


class AdaptationConfig(StrictModel):
    steps: int = Field(default=300, gt=0)
    batch_size: int = Field(default=8, gt=0)
    lr: float = Field(default=5e-4, gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    warmup_steps: int = Field(default=20, ge=0)
    grad_clip: float = Field(default=1.0, gt=0)
    max_seq_len: int = Field(default=512, gt=0)
    memory_budget_fraction: float = Field(default=0.9, gt=0, le=1.0)
    gradient_checkpointing: bool = False
    log_every: int = Field(default=25, gt=0)


@dataclass(frozen=True)
class TrainingExample:
    prompt: str
    completion: str  # includes the terminating newline


@dataclass
class AdaptationResult:
    steps: int
    losses: list[float]
    seconds: float
    preflight_peak_mib: float | None
    peak_mib: float | None
    trainable_params: int
    base_digest_before: str
    base_digest_after: str
    log: list[dict[str, float]] = field(default_factory=list)

    @property
    def base_unchanged(self) -> bool:
        return self.base_digest_before == self.base_digest_after


class InsufficientMemoryError(RuntimeError):
    pass


def base_weights_digest(fm: FoundationModel) -> str:
    """SHA-256 over the base (non-LoRA) parameters and buffers, in memory."""
    h = hashlib.sha256()
    for name, t in sorted(fm.model.state_dict().items()):
        if ".lora_" in name:
            continue
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def encode_batch(
    fm: FoundationModel, examples: Sequence[TrainingExample], max_len: int
) -> dict[str, torch.Tensor]:
    """Right-padded ids with labels on completion tokens only (-100 elsewhere)."""
    tok = fm.tokenizer
    rows, labels = [], []
    for ex in examples:
        p = tok(ex.prompt, add_special_tokens=False)["input_ids"]
        c = tok(ex.completion, add_special_tokens=False)["input_ids"]
        if len(p) + len(c) > max_len:
            raise ValueError(f"training example of {len(p) + len(c)} tokens > max_seq_len")
        rows.append(p + c)
        labels.append([-100] * len(p) + c)
    width = max(len(r) for r in rows)
    pad = tok.pad_token_id
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    lab = torch.full((len(rows), width), -100, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, (r, lb) in enumerate(zip(rows, labels, strict=True)):
        ids[i, : len(r)] = torch.tensor(r)
        lab[i, : len(r)] = torch.tensor(lb)
        mask[i, : len(r)] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": lab}


def _loss(fm: FoundationModel, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean next-token cross-entropy over completion tokens.

    The output projection is applied only at positions that predict a completion token, so the
    ``[batch, length, vocab]`` logits tensor is never built (for a 151k vocabulary it dominated
    training memory).
    """
    batch = {k: v.to(fm.device) for k, v in batch.items()}
    hidden = fm.model.get_decoder()(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
    ).last_hidden_state
    labels = batch["labels"][:, 1:]
    keep = labels != -100
    logits = fm.model.get_output_embeddings()(hidden[:, :-1][keep]).float()
    loss: torch.Tensor = torch.nn.functional.cross_entropy(logits, labels[keep])
    return loss


def preflight(
    fm: FoundationModel, batch: dict[str, torch.Tensor], budget_fraction: float
) -> float | None:
    """Peak memory (MiB) of one forward/backward pass; raises if over budget."""
    if fm.device.type != "cuda":
        return None
    torch.cuda.synchronize(fm.device)
    torch.cuda.reset_peak_memory_stats(fm.device)
    _loss(fm, batch).backward()
    for p in lora_parameters(fm.model):
        p.grad = None
    peak = torch.cuda.max_memory_allocated(fm.device) / 2**20
    total = torch.cuda.get_device_properties(fm.device).total_memory / 2**20
    if peak > budget_fraction * total:
        raise InsufficientMemoryError(
            f"preflight peak {peak:.0f} MiB exceeds budget {budget_fraction:.0%} of "
            f"{total:.0f} MiB; reduce batch_size or max_seq_len, or enable "
            "gradient_checkpointing"
        )
    return peak


def train_adapter(
    fm: FoundationModel,
    sample: Callable[[int, np.random.Generator], list[TrainingExample]],
    cfg: AdaptationConfig,
    rng: np.random.Generator,
    log: Callable[[dict[str, float], int], None] | None = None,
    preflight_examples: Sequence[TrainingExample] | None = None,
) -> AdaptationResult:
    params = lora_parameters(fm.model)
    if not params:
        raise RuntimeError("attach a LoRA adapter before training")
    trainable = [p for p in fm.model.parameters() if p.requires_grad]
    if {id(p) for p in trainable} != {id(p) for p in params}:
        raise RuntimeError("parameters other than the adapter are trainable")
    fm.adapter = None  # the weights are about to change; a saved identity no longer applies
    before = base_weights_digest(fm)

    if cfg.gradient_checkpointing:
        fm.model.gradient_checkpointing_enable()
        fm.model.enable_input_require_grads()
    fm.model.train()
    probe = list(preflight_examples or sample(cfg.batch_size, np.random.default_rng(0)))
    longest = sorted(probe, key=lambda e: len(e.prompt) + len(e.completion))[-cfg.batch_size :]
    peak_pre = preflight(fm, encode_batch(fm, longest, cfg.max_seq_len), cfg.memory_budget_fraction)

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    def schedule(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=fm.dtype == torch.float16)
    if fm.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(fm.device)
    losses: list[float] = []
    entries: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for step in range(cfg.steps):
        batch = encode_batch(fm, sample(cfg.batch_size, rng), cfg.max_seq_len)
        loss = _loss(fm, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip))
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % cfg.log_every == 0 or step + 1 == cfg.steps:
            window = losses[-cfg.log_every :]
            entry: dict[str, float] = {
                "adapt/loss": sum(window) / len(window),
                "adapt/grad_norm": gnorm,
                "adapt/lr": float(sched.get_last_lr()[0]),
            }
            entries.append({"step": float(step + 1), **entry})
            if log:
                log(entry, step + 1)
    seconds = time.perf_counter() - t0
    fm.model.eval()
    if cfg.gradient_checkpointing:
        fm.model.gradient_checkpointing_disable()
    peak = torch.cuda.max_memory_allocated(fm.device) / 2**20 if fm.device.type == "cuda" else None
    return AdaptationResult(
        steps=cfg.steps,
        losses=losses,
        seconds=seconds,
        preflight_peak_mib=peak_pre,
        peak_mib=peak,
        trainable_params=sum(p.numel() for p in params),
        base_digest_before=before,
        base_digest_after=base_weights_digest(fm),
        log=entries,
    )
