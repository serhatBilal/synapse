"""Phase 4 deliverable: sequential learning driven by the hybrid learning controller.

A stream of stages; each stage brings experience of one task (tasks may come back later).
Per stage:

1. **experience**: the current model attempts fresh train- and val-split examples of the
   stage's task; a configurable number of mislabelled records (val prompts labelled ``train``,
   simulating an unreliable source) is mixed in. Every record is validated and handed to the
   controller, which STOREs (admits) or REJECTs it;
2. **skills**: the controller EXTRACTs a skill from admitted train evidence or UPDATEs
   (re-verifies) an approved one;
3. **parameters**:

   * ``mode: controlled``: the controller decides whether to ADAPT; each attempt is planned
     by the controller (strategy, rehearsal tasks, budget), trained on admitted experience
     only, and reviewed on val sets: CONSOLIDATE or ROLLBACK (restore from a verified
     checkpoint). The next strategy is tried after a rollback, within the cost budget;
   * ``mode: naive`` / ``mode: replay``: uncontrolled baselines that update after every
     stage with a fixed strategy and keep every update (``replay`` rehearses the admitted
     experience of all previously trained tasks). Same data, same admission rules;

4. **report only**: test exact match of every task in the stream (accuracy matrix). The
   controller never sees test data.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from pydantic import Field, model_validator

from synapse.controller.controller import LearningController
from synapse.controller.decisions import Measurement
from synapse.controller.learner import AdaptPlan
from synapse.controller.neural_learner import NeuralLearner
from synapse.controller.policy import ControllerPolicy, Strategy
from synapse.core.config import StrictModel
from synapse.core.seeding import derive_seed
from synapse.evaluation.metrics import continual_metrics
from synapse.experience.records import Cost, Experience, Provenance
from synapse.experience.validation import ExperienceValidator
from synapse.experiments.base import Experiment, RunContext, register_experiment
from synapse.experiments.common import check_unique_ids, prepare_model
from synapse.knowledge.base import KnowledgeBase
from synapse.knowledge.semantic import derive_performance
from synapse.neural.models import ModelConfig, TransformerConfig, build_model
from synapse.neural.training import OptimConfig, ScheduleConfig
from synapse.tasks.data import Example, dataset_digest, make_eval_set
from synapse.tasks.families import TaskSpec
from synapse.tasks.vocab import VOCAB_SIZE

Mode = Literal["controlled", "naive", "replay"]


class StageExperience(StrictModel):
    train: int = Field(default=5000, gt=0)
    val: int = Field(default=200, ge=0)
    mislabelled: int = Field(default=50, ge=0)  # val prompts recorded as "train"


class ControlledParams(StrictModel):
    model: ModelConfig = TransformerConfig()
    tasks: list[TaskSpec] = Field(min_length=1)
    stream: list[str] = Field(min_length=1)  # task ids, in order; repeats allowed
    mode: Mode = "controlled"
    policy: ControllerPolicy = ControllerPolicy()
    experience: StageExperience = StageExperience()
    skills: bool = True
    batch_size: int = Field(default=128, gt=0)
    optim: OptimConfig = OptimConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    decision_val_size: int = Field(default=500, gt=0)
    test_size: int = Field(default=500, gt=0)
    store_path: Path | None = None

    @model_validator(mode="after")
    def _check(self) -> ControlledParams:
        check_unique_ids(self.tasks)
        unknown = set(self.stream) - {t.task_id for t in self.tasks}
        if unknown:
            raise ValueError(f"stream names unknown tasks: {sorted(unknown)}")
        return self


def _file_digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:32] if path.is_file() else None


def _slug(task_id: str) -> str:
    return task_id.replace("/", "_").replace(".", "_")


@register_experiment("controlled")
class Controlled(Experiment):
    Params = ControlledParams

    def run(self, ctx: RunContext) -> dict[str, Any]:
        p = cast(ControlledParams, ctx.params)
        dev = ctx.device
        specs = {s.task_id: s for s in p.tasks}
        order = list(dict.fromkeys(p.stream))  # distinct tasks in first-seen order

        model = build_model(p.model, VOCAB_SIZE).to(dev)
        prepare_model(model, p.tasks, dev)
        learner = NeuralLearner(
            model,
            ctx.checkpoints,
            dev,
            name=f"{ctx.config.name}/{p.model.kind}",
            optim=p.optim,
            schedule=p.schedule,
            batch_size=p.batch_size,
            max_target_len=max(s.max_lengths()[1] for s in p.tasks),
            config_hash=ctx.config_hash,
            git_commit=ctx.git_commit,
            source_run=str(ctx.run_dir),
        )
        learner.snapshot("init")
        kb = KnowledgeBase(p.store_path or ctx.run_dir / "knowledge.db")
        controller = LearningController(kb, p.policy, p.tasks)
        validator = ExperienceValidator(p.tasks)
        env_digest = _file_digest(ctx.run_dir / "env.json")

        dseed = derive_seed(ctx.seed, "decision_val")
        val_sets = {t: make_eval_set(specs[t], "val", p.decision_val_size, dseed) for t in order}
        tseed = derive_seed(ctx.seed, "report_test")
        test_sets = {t: make_eval_set(specs[t], "test", p.test_size, tseed) for t in order}

        def measure(task_id: str) -> Measurement:
            exs = val_sets[task_id]
            return controller.measurement(task_id, "val", learner.measure(exs), exs, learner.ref())

        def test_row() -> list[float]:  # report only
            return [learner.measure(test_sets[t]) / len(test_sets[t]) for t in order]

        r_test: list[list[float]] = [test_row()]
        stages: list[dict[str, Any]] = []
        trained: list[str] = []  # baselines: tasks updated on so far
        total_steps = 0
        summary: dict[str, Any] = {"mode": p.mode, "policy": p.policy.label, "stream": p.stream}
        try:
            for stage, task_id in enumerate(p.stream):
                spec = specs[task_id]
                t0 = time.perf_counter()
                info: dict[str, Any] = {"stage": stage, "task": task_id}
                n0 = len(controller.log.all())
                records = self._experience(ctx, p, spec, stage, learner, validator, env_digest)
                screened = controller.screen(records, source=f"stage{stage}")
                info["screen"] = [d.rule for d in screened]
                if p.skills:
                    skill_val = make_eval_set(
                        spec,
                        "val",
                        p.policy.skill_validation_size,
                        derive_seed(ctx.seed, "skill_val", str(stage)),
                    )
                    info["skill"] = controller.consider_skill(spec, skill_val).rule
                if p.mode == "controlled":
                    steps, kept = self._controlled(ctx, controller, learner, spec, stage, measure)
                else:
                    steps, kept = self._baseline(
                        ctx, p, controller, learner, spec, stage, trained, measure
                    )
                total_steps += steps
                info["steps"] = steps
                info["update_kept"] = kept
                info["decisions"] = [
                    f"{d.seq}:{d.type}:{d.rule}" for d in controller.log.all()[n0:]
                ]
                row = test_row()
                r_test.append(row)
                info["test"] = dict(zip(order, row, strict=True))
                info["seconds"] = round(time.perf_counter() - t0, 1)
                ctx.log_metrics(
                    {f"R/{t}/exact_match": v for t, v in zip(order, row, strict=True)}, stage
                )
                ctx.logger.info(
                    "stage %d %s: %s | test %s",
                    stage,
                    task_id,
                    ", ".join(info["decisions"]),
                    [round(v, 3) for v in row],
                )
                stages.append(info)

            stmts = derive_performance(kb.episodic.query(verification="verified"))
            for stmt, evidence in stmts:
                kb.semantic.assert_statement(stmt, evidence)
            controller.log.verify_chain()

            n = len(order)
            first = [p.stream.index(t) for t in order]
            prefix_ok = first == list(range(n))
            summary.update(
                {
                    "tasks": order,
                    "R_test": r_test,
                    "final_test": dict(zip(order, r_test[-1], strict=True)),
                    "final_mean": float(np.mean(r_test[-1])),
                    "metrics": continual_metrics(np.asarray(r_test[: n + 1]))
                    if prefix_ok and n > 1
                    else None,
                    "total_adaptation_steps": total_steps,
                    "decision_counts": controller.log.counts(),
                    "decisions": [
                        {
                            "seq": d.seq,
                            "type": d.type,
                            "rule": d.rule,
                            "subject": d.subject,
                            "explanation": d.explanation,
                        }
                        for d in controller.log.all()
                    ],
                    "protected": controller.protected(),
                    "skills": {s.name: s.status for s in kb.skills.current()},
                    "stages": stages,
                    "statements": len(stmts),
                    "store_counts": kb.store.counts(),
                    "store_digest": kb.store.content_digest(),
                    "final_model": learner.ref().model_dump(),
                    "peak_gpu_mib": torch.cuda.max_memory_allocated(dev) / 2**20
                    if dev.type == "cuda"
                    else None,
                }
            )
        finally:
            kb.close()
        return summary

    # ------------------------------------------------------------------ experience
    def _experience(
        self,
        ctx: RunContext,
        p: ControlledParams,
        spec: TaskSpec,
        stage: int,
        learner: NeuralLearner,
        validator: ExperienceValidator,
        env_digest: str | None,
    ) -> list[Experience]:
        ref = learner.ref()
        e = p.experience
        s = str(stage)
        groups: list[tuple[str, list[Example]]] = [
            ("train", make_eval_set(spec, "train", e.train, derive_seed(ctx.seed, "exp", s, "t")))
        ]
        if e.val:
            groups.append(
                ("val", make_eval_set(spec, "val", e.val, derive_seed(ctx.seed, "exp", s, "v")))
            )
        if e.mislabelled:
            bad = make_eval_set(spec, "val", e.mislabelled, derive_seed(ctx.seed, "exp", s, "m"))
            groups.append(("train", bad))  # wrong label on purpose: an unreliable source
        out: list[Experience] = []
        for split, exs in groups:
            t0 = time.perf_counter()
            attempts = learner.attempt(exs)
            per = (time.perf_counter() - t0) / max(1, len(exs))
            prov = Provenance(
                run_id=ctx.run_id,
                git_commit=ctx.git_commit,
                config_hash=ctx.config_hash,
                environment_digest=env_digest,
                seed=ctx.seed,
                dataset_version=dataset_digest(exs),
            )
            for ex, a in zip(exs, attempts, strict=True):
                raw = Experience(
                    task_id=spec.task_id,
                    family=spec.family,
                    split=split,
                    context=spec.model_dump(mode="json") | {"stage": stage},
                    input=ex.prompt,
                    prediction=a.prediction,
                    actions=("greedy_decode",),
                    confidence=a.confidence,
                    model=ref,
                    provenance=prov,
                    cost=Cost(
                        wall_time_s=per,
                        tokens=len(ex.prompt) + len(a.prediction),
                        device=str(ctx.device),
                    ),
                )
                out.append(validator.validate(raw))
        return out

    # ------------------------------------------------------------------ parameters
    def _controlled(
        self,
        ctx: RunContext,
        controller: LearningController,
        learner: NeuralLearner,
        spec: TaskSpec,
        stage: int,
        measure: Any,
    ) -> tuple[int, bool]:
        decision = controller.decide_adaptation(spec, measure(spec.task_id))
        if decision.type != "ADAPT":
            return 0, False
        steps = 0
        for attempt, strategy in enumerate(decision.measurements["strategies"], start=1):
            plan = controller.plan(decision, strategy, attempt)
            if plan is None:
                break
            pre = learner.ref()
            needed = [spec.task_id, *sorted(set(controller.protected()) - {spec.task_id})]
            before = {t: measure(t) for t in needed}
            train, rehearsal = controller.training_data(plan)
            plan = plan.model_copy(
                update={"train_examples": len(train), "rehearsal_examples": len(rehearsal)}
            )
            report = learner.adapt(plan, train, rehearsal, ctx.seed)
            steps += plan.steps
            cand = learner.snapshot(f"s{stage}-{_slug(spec.task_id)}-a{attempt}")
            after = {t: measure(t) for t in needed}
            review = controller.review(
                decision, plan, before, after, pre, cand, learner.restore, report
            )
            if review.type == "CONSOLIDATE":
                return steps, True
        return steps, False

    def _baseline(
        self,
        ctx: RunContext,
        p: ControlledParams,
        controller: LearningController,
        learner: NeuralLearner,
        spec: TaskSpec,
        stage: int,
        trained: list[str],
        measure: Any,
    ) -> tuple[int, bool]:
        """Uncontrolled update after every stage; every update is kept."""
        rehearse = [t for t in trained if t != spec.task_id] if p.mode == "replay" else []
        strategy: Strategy = "replay" if rehearse else "naive"
        plan = AdaptPlan(
            task_id=spec.task_id,
            strategy=strategy,
            steps=p.policy.steps_per_attempt,
            attempt=1,
            replay_fraction=p.policy.replay_fraction,
            rehearsal_tasks=tuple(rehearse),
        )
        train, rehearsal = controller.training_data(plan)
        plan = plan.model_copy(
            update={"train_examples": len(train), "rehearsal_examples": len(rehearsal)}
        )
        before = measure(spec.task_id)
        pre = learner.ref()
        report = learner.adapt(plan, train, rehearsal, ctx.seed)
        cand = learner.snapshot(f"s{stage}-{_slug(spec.task_id)}-a1")
        after = measure(spec.task_id)
        controller.record_unconditional(spec.task_id, plan, before, after, pre, cand, report)
        if spec.task_id not in trained:
            trained.append(spec.task_id)
        return plan.steps, True
