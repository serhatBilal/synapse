"""Phase 3 deliverable: a foundation model connected to the SYNAPSE architecture.

Procedure, per seed:

1. load the pretrained model from its verified local copy (frozen; ``registry``/``engine``);
2. build few-shot prompts for every task and evaluation split (demonstrations from the train
   split only); the **same prompts** are used for the base and the adapted model;
3. **base evaluation**: greedy answers are parsed, recorded as experiences, verified by the
   reference solvers, and stored in episodic memory (model identity: base digest);
4. **controlled adaptation**: a LoRA adapter is trained on train-split prompts of
   ``adapt_tasks`` only (memory preflight, fixed budget, base weights hashed before/after);
   the adapter is saved, then re-loaded from disk through its integrity checks;
5. **adapted evaluation** on the same prompts (model identity: base digest + adapter digest);
6. **consistency check**: with the adapter switched off, a subset of prompts must reproduce
   the base answers exactly (the comparison is between two states of one model in memory,
   so this verifies that switching adapters off really restores the base model);
7. performance statements for both model identities are derived into semantic memory, and
   ``adapter --derived_from--> base`` and ``adapter --trained_in--> run`` provenance edges are
   added.

Tasks not in ``adapt_tasks`` measure transfer/interference: the adapter never saw them.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from pydantic import Field, model_validator

from synapse.core.config import StrictModel
from synapse.core.seeding import derive_seed, numpy_generator
from synapse.evaluation.metrics import wilson_interval
from synapse.experience.records import Cost, Experience, ModelRef, Provenance
from synapse.experience.validation import ExperienceValidator
from synapse.experiments.base import Experiment, RunContext, register_experiment
from synapse.experiments.common import check_unique_ids
from synapse.foundation.adaptation import AdaptationConfig, TrainingExample, train_adapter
from synapse.foundation.adapters import AdapterStore
from synapse.foundation.codec import CODEC_VERSION
from synapse.foundation.engine import FoundationModel
from synapse.foundation.lora import LoRAConfig, adapters_disabled
from synapse.foundation.prompting import Answer, TaskPrompt, answer, build_prompt, training_example
from synapse.knowledge.base import KnowledgeBase
from synapse.knowledge.semantic import derive_performance
from synapse.tasks.data import (
    SplitName,
    dataset_digest,
    make_eval_set,
    sample_example,
    supported_splits,
)
from synapse.tasks.families import TaskSpec

Precision = Literal["fp32", "fp16", "bf16"]
EVAL_SPLITS: tuple[SplitName, ...] = ("val", "test", "test_length", "test_theta")


def _default_examples() -> dict[SplitName, int]:
    return {"val": 100, "test": 100, "test_length": 100, "test_theta": 100}


class FMAdaptParams(StrictModel):
    model: str
    precision: Precision = "fp32"
    tasks: list[TaskSpec] = Field(min_length=1)
    adapt_tasks: list[str] = Field(min_length=1)  # task ids trained on; the rest are controls
    shots: int = Field(default=3, ge=0)
    examples: dict[SplitName, int] = Field(default_factory=_default_examples)
    max_new_tokens: int = Field(default=24, gt=0)
    batch_size: int = Field(default=16, gt=0)
    lora: LoRAConfig = LoRAConfig()
    adaptation: AdaptationConfig = AdaptationConfig()
    consistency_prompts: int = Field(default=16, ge=1)  # per task, adapter-off re-check
    store_path: Path | None = None

    @model_validator(mode="after")
    def _check(self) -> FMAdaptParams:
        check_unique_ids(self.tasks)
        unknown = set(self.adapt_tasks) - {t.task_id for t in self.tasks}
        if unknown:
            raise ValueError(f"adapt_tasks not among tasks: {sorted(unknown)}")
        if "train" in self.examples:
            raise ValueError("the train split is for adaptation only; evaluate on val/test")
        return self


def _file_digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:32] if path.is_file() else None


@register_experiment("fm_adapt")
class FMAdapt(Experiment):
    Params = FMAdaptParams

    def run(self, ctx: RunContext) -> dict[str, Any]:
        p = cast(FMAdaptParams, ctx.params)
        fm = FoundationModel(p.model, device=ctx.device, precision=p.precision)
        kb = KnowledgeBase(p.store_path or ctx.run_dir / "knowledge.db")
        validator = ExperienceValidator(p.tasks)
        env_digest = _file_digest(ctx.run_dir / "env.json")
        specs = {s.task_id: s for s in p.tasks}
        summary: dict[str, Any] = {"model": fm.describe()}
        try:
            prompts = self._prompts(ctx, p, fm)
            base_ref = fm.model_ref()
            ctx.logger.info("base evaluation (%s)", base_ref.node)
            base = self._evaluate(ctx, p, fm, prompts, base_ref, validator, kb, env_digest)

            # ---------------------------------------------------------- adaptation
            fm.attach_lora(p.lora)
            adapt_specs = [specs[t] for t in p.adapt_tasks]

            def sample(n: int, rng: np.random.Generator) -> list[TrainingExample]:
                out = []
                for _ in range(n):
                    spec = adapt_specs[int(rng.integers(len(adapt_specs)))]
                    ex = sample_example(spec, "train", rng)  # train split only
                    tp = build_prompt(
                        fm, spec, ex, "train", p.shots, ctx.seed, int(rng.integers(1 << 62)), 0
                    )
                    out.append(training_example(tp, spec))
                return out

            rng = numpy_generator(ctx.seed, "fm_adapt", "train")
            result = train_adapter(fm, sample, p.adaptation, rng, log=ctx.log_metrics)
            if not result.base_unchanged:
                raise RuntimeError("base weights changed during adaptation")
            store = AdapterStore(ctx.run_dir / "adapters")
            saved = store.save(
                fm,
                f"lora-s{ctx.seed}",
                metadata={
                    "run_id": ctx.run_id,
                    "config_hash": ctx.config_hash,
                    "git_commit": ctx.git_commit,
                    "adapt_tasks": p.adapt_tasks,
                    "steps": result.steps,
                    "final_loss": result.losses[-1],
                },
            )
            store.load(fm, saved.id)  # round trip through the integrity checks
            adapted_ref = fm.model_ref()
            kb.store.add_edges(
                [
                    (adapted_ref.node, "derived_from", base_ref.node),
                    (adapted_ref.node, "trained_in", f"run:{ctx.run_id}"),
                ]
            )

            ctx.logger.info("adapted evaluation (%s)", adapted_ref.node)
            adapted = self._evaluate(ctx, p, fm, prompts, adapted_ref, validator, kb, env_digest)
            summary["consistency"] = self._consistency(p, fm, prompts, base)

            stmts = derive_performance(kb.episodic.query(verification="verified"))
            for stmt, evidence in stmts:
                kb.semantic.assert_statement(stmt, evidence)

            summary.update(
                {
                    "base_ref": base_ref.model_dump(),
                    "adapted_ref": adapted_ref.model_dump(),
                    "adapter": {
                        "id": saved.id,
                        "digest": saved.digest,
                        "trainable_params": result.trainable_params,
                        "steps": result.steps,
                        "seconds": round(result.seconds, 1),
                        "loss_first": result.losses[0],
                        "loss_last": result.losses[-1],
                        "preflight_peak_mib": result.preflight_peak_mib,
                        "peak_mib": result.peak_mib,
                        "base_unchanged": result.base_unchanged,
                        "log": result.log,
                    },
                    "results": self._compare(p, base, adapted),
                    "statements": len(stmts),
                    "store_counts": kb.store.counts(),
                    "store_digest": kb.store.content_digest(),
                }
            )
        finally:
            kb.close()
            fm.close()
        return summary

    # ------------------------------------------------------------------ prompts
    def _prompts(
        self, ctx: RunContext, p: FMAdaptParams, fm: FoundationModel
    ) -> dict[str, list[TaskPrompt]]:
        out: dict[str, list[TaskPrompt]] = {}
        seed = derive_seed(ctx.seed, "fm_eval")
        for spec in p.tasks:
            for split in supported_splits(spec):
                n = p.examples.get(split, 0)
                if split not in EVAL_SPLITS or n <= 0:
                    continue
                exs = make_eval_set(spec, split, n, seed)
                out[f"{split}/{spec.task_id}"] = [
                    build_prompt(fm, spec, ex, split, p.shots, seed, i, p.max_new_tokens)
                    for i, ex in enumerate(exs)
                ]
        return out

    # ------------------------------------------------------------------ evaluation
    def _evaluate(
        self,
        ctx: RunContext,
        p: FMAdaptParams,
        fm: FoundationModel,
        prompts: dict[str, list[TaskPrompt]],
        ref: ModelRef,
        validator: ExperienceValidator,
        kb: KnowledgeBase,
        env_digest: str | None,
    ) -> dict[str, list[Answer]]:
        specs = {s.task_id: s for s in p.tasks}
        results: dict[str, list[Answer]] = {}
        for key, tps in prompts.items():
            task_id = key.split("/", 1)[1]
            spec = specs[task_id]
            prov = Provenance(
                run_id=ctx.run_id,
                git_commit=ctx.git_commit,
                config_hash=ctx.config_hash,
                environment_digest=env_digest,
                seed=ctx.seed,
                dataset_version=dataset_digest([tp.example for tp in tps]),
            )
            t0 = time.perf_counter()
            answers = answer(fm, tps, spec.family, p.max_new_tokens, p.batch_size)
            per_example = (time.perf_counter() - t0) / len(answers)
            records = [
                validator.validate(self._record(spec, a, ref, prov, per_example, ctx.device))
                for a in answers
            ]
            rejected = [r for r in records if r.verification.status == "rejected"]
            if rejected:
                raise RuntimeError(
                    f"{len(rejected)} records rejected for {key}: {rejected[0].verification.issues}"
                )
            for a, r in zip(answers, records, strict=True):
                if (r.outcome == "success") != a.correct:
                    raise RuntimeError(f"verifier and direct comparison disagree on {key}")
            kb.episodic.add(records)
            results[key] = answers
            em = sum(a.correct for a in answers) / len(answers)
            ctx.logger.info("%s %s: exact match %.3f", ref.checkpoint_id, key, em)
        return results

    @staticmethod
    def _record(
        spec: TaskSpec,
        a: Answer,
        ref: ModelRef,
        prov: Provenance,
        per_example: float,
        device: torch.device,
    ) -> Experience:
        tp = a.prompt
        return Experience(
            task_id=spec.task_id,
            family=spec.family,
            split=tp.split,
            context={
                "task": spec.model_dump(mode="json"),
                "codec": CODEC_VERSION,
                "demonstrations": [[list(d.prompt), list(d.target)] for d in tp.demos],
                "prompt_sha256": hashlib.sha256(tp.text.encode()).hexdigest(),
                "decoding": "greedy",
            },
            input=tp.example.prompt,
            # unparsable text is recorded as an empty prediction: a verified failure
            prediction=a.prediction if a.prediction is not None else (),
            strategy=f"few_shot_{len(tp.demos)}",
            actions=(f"emit:{a.generation.text}",),
            feedback=None if a.prediction is not None else "output could not be parsed",
            confidence=a.generation.confidence,
            model=ref,
            provenance=prov,
            cost=Cost(
                wall_time_s=per_example,
                tokens=a.generation.prompt_tokens + a.generation.new_tokens,
                device=str(device),
            ),
        )

    def _consistency(
        self,
        p: FMAdaptParams,
        fm: FoundationModel,
        prompts: dict[str, list[TaskPrompt]],
        base: dict[str, list[Answer]],
    ) -> dict[str, Any]:
        """With adapters off, the model must reproduce the base answers on a subset."""
        specs = {s.task_id: s for s in p.tasks}
        # whole batches only: left padding depends on batch composition, so a partial batch
        # could change numerics and the comparison would no longer test the adapter switch
        k = p.batch_size * -(-p.consistency_prompts // p.batch_size)
        checked = 0
        with adapters_disabled(fm.model):
            for key, tps in prompts.items():
                if not key.startswith("val/"):
                    continue
                sub = tps[:k]
                spec = specs[key.split("/", 1)[1]]
                again = answer(fm, sub, spec.family, p.max_new_tokens, p.batch_size)
                for a, b in zip(again, base[key], strict=False):
                    if a.generation.text != b.generation.text:
                        raise RuntimeError(f"adapter-off output differs from base on {key}")
                checked += len(sub)
        return {"adapter_off_matches_base": True, "prompts_checked": checked}

    # ------------------------------------------------------------------ summary
    @staticmethod
    def _compare(
        p: FMAdaptParams, base: dict[str, list[Answer]], adapted: dict[str, list[Answer]]
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        trained = set(p.adapt_tasks)
        for key in base:
            task_id = key.split("/", 1)[1]
            b, a = base[key], adapted[key]
            kb_, ka = sum(x.correct for x in b), sum(x.correct for x in a)
            n = len(b)
            out[key] = {
                "trained": task_id in trained,
                "n": n,
                "base": kb_ / n,
                "base_interval": wilson_interval(kb_, n),
                "adapted": ka / n,
                "adapted_interval": wilson_interval(ka, n),
                "delta": (ka - kb_) / n,
                "base_parse_rate": sum(x.prediction is not None for x in b) / n,
                "adapted_parse_rate": sum(x.prediction is not None for x in a) / n,
            }
        return out
