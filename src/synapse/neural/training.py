"""Training primitives shared by all experiments: optimizer/scheduler registry, loss, one step."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import nn

from synapse.core.config import StrictModel
from synapse.neural.models import SequenceModel
from synapse.tasks.data import Batch


class OptimConfig(StrictModel):
    name: Literal["adamw", "sgd"] = "adamw"
    lr: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    betas: tuple[float, float] = (0.9, 0.98)
    momentum: float = Field(default=0.9, ge=0.0)
    grad_clip: float | None = Field(default=1.0, gt=0.0)


class ScheduleConfig(StrictModel):
    name: Literal["constant", "cosine"] = "constant"
    warmup_steps: int = Field(default=0, ge=0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)


def build_optimizer(cfg: OptimConfig, params: Iterable[nn.Parameter]) -> torch.optim.Optimizer:
    if cfg.name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
    return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)


def build_scheduler(
    cfg: ScheduleConfig, opt: torch.optim.Optimizer, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(step: int) -> float:
        if cfg.warmup_steps and step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        if cfg.name == "constant":
            return 1.0
        span = max(1, total_steps - cfg.warmup_steps)
        progress = min(1.0, (step - cfg.warmup_steps) / span)
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def masked_cross_entropy(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean cross entropy over real target tokens (padding excluded)."""
    loss = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction="none")
    m = mask.flatten().float()
    return (loss * m).sum() / m.sum().clamp_min(1.0)


def grad_norm(model: nn.Module) -> float:
    norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def train_step(
    model: SequenceModel,
    batch: Batch,
    opt: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    grad_clip: float | None = None,
    extra_loss: Callable[[], torch.Tensor] | None = None,
) -> dict[str, float]:
    """One optimisation step. ``extra_loss`` adds e.g. a regularisation penalty (EWC)."""
    model.train()
    task_loss = masked_cross_entropy(model.target_logits(batch), batch.target, batch.target_mask)
    loss = task_loss
    stats: dict[str, float] = {}
    if extra_loss is not None:
        penalty = extra_loss()
        loss = loss + penalty
        stats["penalty"] = float(penalty.detach())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    stats["grad_norm"] = grad_norm(model)
    if grad_clip is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    if scheduler is not None:
        scheduler.step()
    stats["loss"] = float(task_loss.detach())
    stats["lr"] = float(opt.param_groups[0]["lr"])
    return stats


def flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()]).clone()


def weight_change(before: torch.Tensor, model: nn.Module) -> dict[str, float]:
    """L2 distance between a parameter snapshot and the current parameters (absolute, relative)."""
    after = flat_params(model)
    dist = float((after - before).norm())
    return {"l2": dist, "relative": dist / max(float(before.norm()), 1e-12)}
