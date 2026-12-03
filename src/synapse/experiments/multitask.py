"""Multitask training with held-out evaluation.

Trains one model on a uniform mixture of ``train_tasks`` and measures, on data never used for
training: the test split (unseen inputs), ``test_length`` (longer inputs), ``test_theta``
(held-out rule parameters), and ``eval_tasks``, which are never trained on (e.g. held-out
compositions). Used to check that each model can learn each task family, and how it
generalises.
"""

from __future__ import annotations

import time
from typing import Any, cast

import torch
from pydantic import Field, model_validator

from synapse.core.config import StrictModel
from synapse.evaluation.evaluator import evaluate, evaluate_many
from synapse.evaluation.metrics import steps_to_threshold
from synapse.experiments.base import Experiment, RunContext, register_experiment
from synapse.experiments.common import build_eval_sets, check_unique_ids, prepare_model
from synapse.neural.models import ModelConfig, TransformerConfig, build_model
from synapse.neural.training import (
    OptimConfig,
    ScheduleConfig,
    build_optimizer,
    build_scheduler,
    train_step,
)
from synapse.tasks.data import ALL_SPLITS, TaskStream, collate
from synapse.tasks.families import TaskSpec
from synapse.tasks.vocab import VOCAB_SIZE


class MultitaskParams(StrictModel):
    model: ModelConfig = TransformerConfig()
    train_tasks: list[TaskSpec] = Field(min_length=1)
    eval_tasks: list[TaskSpec] = Field(default_factory=list)
    steps: int = Field(default=2000, gt=0)
    batch_size: int = Field(default=128, gt=0)
    optim: OptimConfig = OptimConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    eval_every: int = Field(default=250, gt=0)
    log_every: int = Field(default=50, gt=0)
    eval_size: int = Field(default=500, gt=0)
    threshold: float = Field(default=0.9, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _ids(self) -> MultitaskParams:
        check_unique_ids([*self.train_tasks, *self.eval_tasks])
        return self


@register_experiment("multitask")
class Multitask(Experiment):
    Params = MultitaskParams

    def run(self, ctx: RunContext) -> dict[str, Any]:
        p = cast(MultitaskParams, ctx.params)
        dev = ctx.device
        model = build_model(p.model, VOCAB_SIZE).to(dev)
        prepare_model(model, [*p.train_tasks, *p.eval_tasks], dev)
        opt = build_optimizer(p.optim, model.parameters())
        sched = build_scheduler(p.schedule, opt, p.steps)
        stream = TaskStream(p.train_tasks, ctx.seed)

        val_sets = build_eval_sets(p.train_tasks, ["val"], p.eval_size, ctx.seed, dev)
        test_splits = [s for s in ALL_SPLITS if s not in ("train", "val")]
        final_sets = build_eval_sets(p.train_tasks, test_splits, p.eval_size, ctx.seed, dev)
        final_sets |= build_eval_sets(p.eval_tasks, ["test"], p.eval_size, ctx.seed, dev)

        curves: dict[str, list[tuple[int, float]]] = {name: [] for name in val_sets}
        start = 0
        if ctx.resumed and ctx.checkpoints.latest() is not None:
            manifest, extra = ctx.checkpoints.load(model, optimizer=opt, scheduler=sched)
            stream.set_state(extra["stream"])
            curves = {k: [tuple(x) for x in v] for k, v in extra["curves"].items()}
            start = manifest.step

        ctx.logger.info("model %s: %d parameters", p.model.kind, model.num_parameters())
        every = ctx.config.checkpoint.every_n_steps
        t0 = time.perf_counter()
        for step in range(start + 1, p.steps + 1):
            stats = train_step(
                model,
                collate(stream.sample(p.batch_size)).to(dev),
                opt,
                sched,
                grad_clip=p.optim.grad_clip,
            )
            if step % p.log_every == 0:
                ctx.log_metrics({f"train/{k}": v for k, v in stats.items()}, step)
            if step % p.eval_every == 0 or step == p.steps:
                for name, es in val_sets.items():
                    em = evaluate(model, es).exact_match
                    curves[name].append((step, em))
                    ctx.log_metrics({f"{name}/exact_match": em}, step)
            if every is not None and step % every == 0:
                ctx.save_checkpoint(
                    model,
                    step,
                    optimizer=opt,
                    scheduler=sched,
                    extra_state={"stream": stream.get_state(), "curves": curves},
                )
        train_time = time.perf_counter() - t0

        final = {
            name: r.as_dict() for name, r in evaluate_many(model, list(final_sets.values())).items()
        }
        ctx.log_metrics({f"{k}/exact_match": v["exact_match"] for k, v in final.items()}, p.steps)
        return {
            "final": final,
            "steps_to_threshold": {
                name: steps_to_threshold(curve, p.threshold) for name, curve in curves.items()
            },
            "val_curves": curves,
            "n_params": model.num_parameters(),
            "train_examples": p.steps * p.batch_size,
            "steps_per_s": (p.steps - start) / train_time if train_time > 0 else None,
            "dataset_digests": {n: s.digest for n, s in (val_sets | final_sets).items()},
            "peak_gpu_mib": torch.cuda.max_memory_allocated(dev) / 2**20
            if dev.type == "cuda"
            else None,
        }
