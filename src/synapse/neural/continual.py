"""Continual-learning baselines (synapse.md section 7). These are established methods
implemented as reference points, not SYNAPSE contributions.

* ``ReservoirBuffer``: experience replay with reservoir sampling (every example seen so far
  has equal probability of being in the buffer). It only ever receives training-stream
  examples, so it cannot leak val/test data.
* ``EWC``: Elastic Weight Consolidation (Kirkpatrick et al., 2017). After each task, a
  diagonal Fisher estimate F and the parameters theta* are stored. Training on later tasks
  adds (lambda/2) * sum_k sum_i F_k,i (theta_i - theta*_k,i)^2. The Fisher is the *empirical*
  Fisher (squared per-example gradients of the loss at the true targets), a common
  approximation of the true Fisher, which would sample targets from the model.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from synapse.neural.models import SequenceModel
from synapse.neural.training import masked_cross_entropy
from synapse.tasks.data import Example, collate


class ReservoirBuffer:
    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.rng = rng
        self.items: list[Example] = []
        self.seen = 0

    def __len__(self) -> int:
        return len(self.items)

    def add(self, examples: Sequence[Example]) -> None:
        for ex in examples:
            self.seen += 1
            if len(self.items) < self.capacity:
                self.items.append(ex)
            else:
                j = int(self.rng.integers(self.seen))
                if j < self.capacity:
                    self.items[j] = ex

    def sample(self, n: int) -> list[Example]:
        if not self.items:
            return []
        idx = self.rng.integers(len(self.items), size=n)
        return [self.items[int(i)] for i in idx]

    def task_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ex in self.items:
            counts[ex.task_id] = counts.get(ex.task_id, 0) + 1
        return counts


class EWC:
    def __init__(self, lam: float) -> None:
        if lam < 0:
            raise ValueError("lambda must be non-negative")
        self.lam = lam
        self.anchors: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []

    def consolidate(
        self, model: SequenceModel, examples: Sequence[Example], device: torch.device
    ) -> dict[str, float]:
        """Estimate the diagonal empirical Fisher on ``examples`` and anchor current weights."""
        params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        fisher = {n: torch.zeros_like(p) for n, p in params.items()}
        was_training = model.training
        model.train(False)  # Fisher of the deterministic (no-dropout) model
        try:
            for ex in examples:  # per-example gradients: batch size 1 is the definition
                batch = collate([ex]).to(device)
                model.zero_grad(set_to_none=True)
                masked_cross_entropy(
                    model.target_logits(batch), batch.target, batch.target_mask
                ).backward()
                for n, p in params.items():
                    if p.grad is not None:
                        fisher[n] += p.grad.detach() ** 2
        finally:
            model.zero_grad(set_to_none=True)
            model.train(was_training)
        for n in fisher:
            fisher[n] /= len(examples)
        anchor = {n: p.detach().clone() for n, p in params.items()}
        self.anchors.append((fisher, anchor))
        total = torch.stack([f.sum() for f in fisher.values()]).sum()
        return {
            "fisher_sum": float(total),
            "fisher_max": float(max(f.max() for f in fisher.values())),
        }

    def penalty(self, model: SequenceModel) -> torch.Tensor:
        device = next(model.parameters()).device
        total = torch.zeros((), device=device)
        for fisher, anchor in self.anchors:
            for n, p in model.named_parameters():
                if n in fisher:
                    total = total + (fisher[n] * (p - anchor[n]) ** 2).sum()
        return 0.5 * self.lam * total

    def state(self) -> list[dict[str, Any]]:
        return [{"fisher": f, "anchor": a} for f, a in self.anchors]

    def load_state(self, state: list[dict[str, Any]], device: torch.device) -> None:
        self.anchors = [
            (
                {k: v.to(device) for k, v in s["fisher"].items()},
                {k: v.to(device) for k, v in s["anchor"].items()},
            )
            for s in state
        ]
