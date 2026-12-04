"""``Learner`` for the Neural Research Engine: a sequence model with checkpointed states.

Every state the controller refers to is a pinned checkpoint (SHA-256 verified on load), and a
model reference always carries the checkpoint id and the weights digest of the parameters in
memory. ``restore`` reloads from disk and returns the identity actually loaded, which the
controller compares with the requested one.

Adaptation strategies (``AdaptPlan.strategy``):

* ``naive``: fine-tune on the target task's admitted experience only;
* ``replay``: each batch mixes the target task's experience with admitted experience of the
  protected tasks (``replay_fraction`` of the batch), i.e. rehearsal from episodic memory.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from synapse.controller.learner import AdaptPlan, Attempt
from synapse.core.checkpoint import CheckpointManager, weights_digest
from synapse.core.seeding import numpy_generator
from synapse.evaluation.evaluator import EvalSet, evaluate
from synapse.experience.records import ModelRef
from synapse.neural.inference import greedy_decode
from synapse.neural.models import SequenceModel
from synapse.neural.training import (
    OptimConfig,
    ScheduleConfig,
    build_optimizer,
    build_scheduler,
    flat_params,
    train_step,
    weight_change,
)
from synapse.tasks.data import Example, collate


class NeuralLearner:
    def __init__(
        self,
        model: SequenceModel,
        checkpoints: CheckpointManager,
        device: torch.device,
        *,
        name: str,
        optim: OptimConfig,
        schedule: ScheduleConfig,
        batch_size: int,
        max_target_len: int,
        eval_batch_size: int = 512,
        config_hash: str | None = None,
        git_commit: str | None = None,
        source_run: str | None = None,
    ) -> None:
        self.model = model
        self.checkpoints = checkpoints
        self.device = device
        self.name = name
        self.optim = optim
        self.schedule = schedule
        self.batch_size = batch_size
        self.max_target_len = max_target_len
        self.eval_batch_size = eval_batch_size
        self.config_hash = config_hash
        self.git_commit = git_commit
        self.source_run = source_run
        self.step = 0
        self._current: str | None = None  # checkpoint id matching the parameters, if any

    # ------------------------------------------------------------------ identity
    def _ref(self, ckpt_id: str) -> ModelRef:
        return ModelRef(
            kind="neural",
            name=self.name,
            checkpoint_id=ckpt_id,
            weights_digest=weights_digest(self.model),
            source_run=self.source_run,
            config_hash=self.config_hash,
            git_commit=self.git_commit,
        )

    def ref(self) -> ModelRef:
        if self._current is None:
            raise RuntimeError("parameters changed since the last snapshot; snapshot first")
        return self._ref(self._current)

    def snapshot(self, label: str) -> ModelRef:
        m = self.checkpoints.save(
            self.model,
            step=self.step,
            name=label,
            pinned=True,
            parent_id=self._current,
            config_hash=self.config_hash,
            git_commit=self.git_commit,
            metadata={"digest": weights_digest(self.model)},
        )
        self._current = m.id
        return self._ref(m.id)

    def restore(self, ref: ModelRef) -> ModelRef:
        if ref.checkpoint_id is None:
            raise ValueError("cannot restore a reference without a checkpoint id")
        manifest, _ = self.checkpoints.load(
            self.model, ref.checkpoint_id, restore_rng=False, verify=True
        )
        self._current = manifest.id
        self.step = manifest.step
        self.model.eval()
        return self._ref(manifest.id)

    # ------------------------------------------------------------------ measurement
    def measure(self, examples: Sequence[Example]) -> int:
        res = evaluate(self.model, EvalSet("measure", list(examples), self.device))
        return round(res.exact_match * len(examples))

    def attempt(self, examples: Sequence[Example]) -> list[Attempt]:
        decoded = greedy_decode(
            self.model,
            [e.prompt for e in examples],
            self.max_target_len,
            self.device,
            self.eval_batch_size,
        )
        return [Attempt(tuple(d.tokens), d.confidence) for d in decoded]

    # ------------------------------------------------------------------ adaptation
    def adapt(
        self, plan: AdaptPlan, train: Sequence[Example], rehearsal: Sequence[Example], seed: int
    ) -> dict[str, Any]:
        if not train:
            raise ValueError("no training examples")
        if plan.strategy == "replay" and not rehearsal:
            raise ValueError("replay strategy without rehearsal examples")
        rng: np.random.Generator = numpy_generator(
            seed, "adapt", plan.task_id, plan.strategy, str(plan.attempt)
        )
        opt = build_optimizer(self.optim, self.model.parameters())
        sched = build_scheduler(self.schedule, opt, plan.steps)
        n_replay = round(self.batch_size * plan.replay_fraction) if plan.strategy == "replay" else 0
        before = flat_params(self.model)
        losses: list[float] = []
        t0 = time.perf_counter()
        for _ in range(plan.steps):
            idx = rng.integers(len(train), size=self.batch_size - n_replay)
            batch = [train[int(i)] for i in idx]
            if n_replay:
                ridx = rng.integers(len(rehearsal), size=n_replay)
                batch += [rehearsal[int(i)] for i in ridx]
            stats = train_step(
                self.model,
                collate(batch).to(self.device),
                opt,
                sched,
                grad_clip=self.optim.grad_clip,
            )
            losses.append(stats["loss"])
        self.step += plan.steps
        self._current = None
        self.model.eval()
        return {
            "steps": plan.steps,
            "train_examples": len(train),
            "rehearsal_examples": len(rehearsal),
            "loss_first": losses[0],
            "loss_last": float(np.mean(losses[-50:])),
            "weight_change": weight_change(before, self.model),
            "wall_time_s": time.perf_counter() - t0,
        }
