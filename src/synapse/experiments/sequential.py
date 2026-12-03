"""Sequential task learning: measures acquisition, retention, transfer and forgetting.

Tasks are learned one after another (stage i trains on ``tasks[i]``). After every stage, every
task's *test* split is evaluated, which fills the accuracy matrix R (see
``synapse.evaluation.metrics``). During training, every task's *val* split is evaluated
periodically, which gives retention curves. Test data is never used for decisions.

Methods (one per run; compare runs with the same seed and task sequence):

* ``naive``: fine-tune one model sequentially (lower bound: expected to forget).
* ``joint``: stage i trains on a uniform mixture of tasks[0..i] (cumulative multitask upper
  bound for retention; it sees all past data).
* ``independent``: a fresh model per task; R[i, j] for j <= i uses model j (no forgetting and
  no transfer by construction).
* ``replay``: naive plus a reservoir buffer over all training examples seen so far, mixed
  into each batch from stage 1 on (standard experience replay; the buffer also holds
  current-task examples).
* ``ewc``: naive plus the EWC penalty (Kirkpatrick et al., 2017).

Consistency built in: stage 0 is identical across naive, replay, ewc and independent (same
initialisation, same data stream, empty buffer, no penalty yet). The tests check this.

Checkpoints are written at the end of each stage (pinned) and hold everything needed to
resume at the next stage boundary; progress within a stage is not resumable.
"""

from __future__ import annotations

import time
from typing import Any, Literal, cast

import numpy as np
import torch
from pydantic import Field, model_validator

from synapse.core.config import StrictModel
from synapse.core.seeding import derive_seed, numpy_generator
from synapse.evaluation.evaluator import EvalSet, evaluate
from synapse.evaluation.metrics import continual_metrics, steps_to_threshold
from synapse.experiments.base import Experiment, RunContext, register_experiment
from synapse.experiments.common import build_eval_sets, check_unique_ids, prepare_model
from synapse.neural.continual import EWC, ReservoirBuffer
from synapse.neural.models import ModelConfig, SequenceModel, TransformerConfig, build_model
from synapse.neural.training import (
    OptimConfig,
    ScheduleConfig,
    build_optimizer,
    build_scheduler,
    flat_params,
    train_step,
    weight_change,
)
from synapse.tasks.data import Example, TaskStream, collate
from synapse.tasks.families import TaskSpec
from synapse.tasks.vocab import VOCAB_SIZE

Method = Literal["naive", "joint", "independent", "replay", "ewc"]


class SequentialParams(StrictModel):
    model: ModelConfig = TransformerConfig()
    tasks: list[TaskSpec] = Field(min_length=2)
    method: Method = "naive"
    steps_per_task: int = Field(default=1500, gt=0)
    batch_size: int = Field(default=128, gt=0)
    optim: OptimConfig = OptimConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    reset_optimizer: bool = True
    replay_capacity: int = Field(default=2000, gt=0)
    replay_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    ewc_lambda: float = Field(default=100.0, ge=0.0)
    ewc_samples: int = Field(default=200, gt=0)
    eval_every: int = Field(default=250, gt=0)
    log_every: int = Field(default=50, gt=0)
    eval_size: int = Field(default=500, gt=0)
    threshold: float = Field(default=0.9, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _ids(self) -> SequentialParams:
        check_unique_ids(self.tasks)
        return self


def _examples_to_state(examples: list[Example]) -> list[tuple[str, list[int], list[int]]]:
    return [(e.task_id, list(e.prompt), list(e.target)) for e in examples]


def _examples_from_state(state: list[Any]) -> list[Example]:
    return [Example(t, tuple(p), tuple(g)) for t, p, g in state]


@register_experiment("sequential")
class Sequential(Experiment):
    Params = SequentialParams

    def run(self, ctx: RunContext) -> dict[str, Any]:
        p = cast(SequentialParams, ctx.params)
        dev = ctx.device
        n_tasks = len(p.tasks)
        ids = [t.task_id for t in p.tasks]

        model = build_model(p.model, VOCAB_SIZE).to(dev)
        prepare_model(model, p.tasks, dev)
        test_sets = build_eval_sets(p.tasks, ["test"], p.eval_size, ctx.seed, dev)
        val_sets = build_eval_sets(p.tasks, ["val"], p.eval_size, ctx.seed, dev)
        test_list = [test_sets[f"test/{i}"] for i in ids]

        buffer = ReservoirBuffer(p.replay_capacity, numpy_generator(ctx.seed, "replay"))
        ewc = EWC(p.ewc_lambda)
        independent: list[dict[str, torch.Tensor]] = []
        r_em: list[list[float]] = []
        r_tok: list[list[float]] = []
        curves: dict[str, list[tuple[int, float]]] = {f"val/{i}": [] for i in ids}
        stage_info: list[dict[str, Any]] = []
        first_stage, global_step = 0, 0

        if ctx.resumed and ctx.checkpoints.latest() is not None:
            manifest, extra = ctx.checkpoints.load(model)
            first_stage, global_step = extra["stage"] + 1, manifest.step
            r_em, r_tok, stage_info = extra["r_em"], extra["r_tok"], extra["stage_info"]
            curves = {k: [tuple(x) for x in v] for k, v in extra["curves"].items()}
            buffer.items = _examples_from_state(extra["replay_items"])
            buffer.seen = extra["replay_seen"]
            buffer.rng.bit_generator.state = extra["replay_rng"]
            ewc.load_state(extra["ewc"], dev)
            independent = extra["independent"]
            ctx.logger.info("resumed after stage %d", extra["stage"])
        else:
            row = [evaluate(model, s) for s in test_list]  # untrained reference b_j
            r_em.append([r.exact_match for r in row])
            r_tok.append([r.token_acc for r in row])

        for stage in range(first_stage, n_tasks):
            if p.method == "independent" and stage > 0:
                torch.manual_seed(derive_seed(ctx.seed, "independent", str(stage)))
                model = build_model(p.model, VOCAB_SIZE).to(dev)
            info = self._train_stage(
                ctx, p, model, stage, buffer, ewc, curves, val_sets, global_step
            )
            global_step += p.steps_per_task

            if p.method == "ewc":
                fisher_stream = TaskStream([p.tasks[stage]], ctx.seed, name=f"fisher{stage}")
                info["ewc"] = ewc.consolidate(model, fisher_stream.sample(p.ewc_samples), dev)

            if p.method == "independent":
                independent.append(
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                )
                own = evaluate(model, test_list[stage])
                prev_em = r_em[-1]
                prev_tok = r_tok[-1]
                row_em = [*prev_em[:stage], own.exact_match, *r_em[0][stage + 1 :]]
                row_tok = [*prev_tok[:stage], own.token_acc, *r_tok[0][stage + 1 :]]
            else:
                results = [evaluate(model, s) for s in test_list]
                row_em = [r.exact_match for r in results]
                row_tok = [r.token_acc for r in results]
            r_em.append(row_em)
            r_tok.append(row_tok)
            ctx.log_metrics(
                {f"R/{ids[j]}/exact_match": v for j, v in enumerate(row_em)}, global_step
            )
            stage_info.append(info)
            ctx.logger.info(
                "stage %d (%s) done: test exact match %s",
                stage,
                ids[stage],
                [round(v, 3) for v in row_em],
            )

            ctx.save_checkpoint(
                model,
                global_step,
                name=f"stage{stage}",
                pinned=True,
                extra_state={
                    "stage": stage,
                    "r_em": r_em,
                    "r_tok": r_tok,
                    "stage_info": stage_info,
                    "curves": curves,
                    "replay_items": _examples_to_state(buffer.items),
                    "replay_seen": buffer.seen,
                    "replay_rng": buffer.rng.bit_generator.state,
                    "ewc": ewc.state(),
                    "independent": independent,
                },
                metadata={"task": ids[stage], "method": p.method},
            )

        r = np.asarray(r_em)
        return {
            "method": p.method,
            "tasks": ids,
            "metrics": continual_metrics(r),
            "metrics_token_acc": continual_metrics(np.asarray(r_tok)),
            "R_exact_match": r_em,
            "R_token_acc": r_tok,
            "stages": stage_info,
            "val_curves": curves,
            "n_params": model.num_parameters(),
            "dataset_digests": {n: s.digest for n, s in (test_sets | val_sets).items()},
            "peak_gpu_mib": torch.cuda.max_memory_allocated(dev) / 2**20
            if dev.type == "cuda"
            else None,
        }

    def _train_stage(
        self,
        ctx: RunContext,
        p: SequentialParams,
        model: SequenceModel,
        stage: int,
        buffer: ReservoirBuffer,
        ewc: EWC,
        curves: dict[str, list[tuple[int, float]]],
        val_sets: dict[str, EvalSet],
        step_offset: int,
    ) -> dict[str, Any]:
        task = p.tasks[stage]
        specs = p.tasks[: stage + 1] if p.method == "joint" else [task]
        stream = TaskStream(specs, ctx.seed, name=f"stage{stage}")
        opt = build_optimizer(p.optim, model.parameters())
        sched = build_scheduler(p.schedule, opt, p.steps_per_task)
        penalty = (lambda: ewc.penalty(model)) if p.method == "ewc" and ewc.anchors else None
        n_replay = round(p.batch_size * p.replay_fraction)
        before = flat_params(model)
        own_curve: list[tuple[int, float]] = []
        t0 = time.perf_counter()

        for local in range(1, p.steps_per_task + 1):
            step = step_offset + local
            # Replay starts at stage 1: in stage 0 there is no past experience, and replaying
            # the current task's own recent examples would make stage 0 differ from naive.
            if p.method == "replay" and stage > 0 and len(buffer) > 0:
                fresh = stream.sample(p.batch_size - n_replay)
                examples = fresh + buffer.sample(n_replay)
            else:
                fresh = examples = stream.sample(p.batch_size)
            if p.method == "replay":
                buffer.add(fresh)
            stats = train_step(
                model,
                collate(examples).to(ctx.device),
                opt,
                sched,
                grad_clip=p.optim.grad_clip,
                extra_loss=penalty,
            )
            if local % p.log_every == 0:
                ctx.log_metrics({f"train/{k}": v for k, v in stats.items()}, step)
            if local % p.eval_every == 0 or local == p.steps_per_task:
                for name, es in val_sets.items():
                    em = evaluate(model, es).exact_match
                    curves[name].append((step, em))
                    ctx.log_metrics({f"{name}/exact_match": em}, step)
                    if name == f"val/{task.task_id}":
                        own_curve.append((local, em))
        return {
            "task": task.task_id,
            "train_time_s": time.perf_counter() - t0,
            "steps_to_threshold": steps_to_threshold(own_curve, p.threshold),
            "weight_change": weight_change(before, model),
            "replay_task_counts": buffer.task_counts() if p.method == "replay" else None,
        }
