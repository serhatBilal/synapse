"""Phase 2 deliverable: record and organise verified experience.

Procedure, per seed:

1. load a model from a completed run (checkpoint verified by SHA-256), or no model
   (``source_run: null``: observation-only experiences, i.e. the task's verified outputs);
2. for each task and split, draw distinct examples, greedy-decode, and build experience
   records with full provenance;
3. validate every record (reference solver, split recomputation, provenance) and store it in
   episodic memory;
4. derive performance statements into semantic memory;
5. for string tasks, induce candidate skills from **train-split** experiences, validate them on
   fresh **val-split** examples, approve or reject them under an explicit policy, and measure
   approved skills on the **test** split (reported only; no decision reads test results).

Consistency check: greedy exact match must equal the evaluator's teacher-forced exact match
on the same examples (both models; see ``synapse.neural.models``). A mismatch fails the run.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, cast

import torch
import yaml
from pydantic import Field, model_validator

from synapse.core.checkpoint import CheckpointManager, weights_digest
from synapse.core.config import StrictModel
from synapse.core.seeding import derive_seed
from synapse.evaluation.evaluator import EvalSet, evaluate
from synapse.evaluation.skill_eval import evaluate_skill
from synapse.experience.records import Cost, Experience, ModelRef, Provenance
from synapse.experience.validation import ExperienceValidator
from synapse.experiments.base import Experiment, RunContext, register_experiment
from synapse.experiments.common import check_unique_ids
from synapse.knowledge.base import KnowledgeBase
from synapse.knowledge.induction import (
    STRING_FAMILIES,
    PairSource,
    induce_string_skill,
)
from synapse.knowledge.semantic import derive_performance
from synapse.knowledge.skills import SkillPolicy
from synapse.neural.inference import greedy_decode
from synapse.neural.models import SequenceModel, build_model
from synapse.tasks.data import SplitName, dataset_digest, make_eval_set, supported_splits
from synapse.tasks.families import TaskSpec
from synapse.tasks.vocab import VOCAB_SIZE


def _default_examples() -> dict[SplitName, int]:
    return {"train": 500, "val": 200, "test": 200}


class CollectParams(StrictModel):
    # A run directory (``.../seed_<s>``) or a sweep directory: if ``<source_run>/seed_<seed>``
    # exists, each seed uses the model trained with the same seed.
    source_run: Path | None = None
    checkpoint: str | None = None  # checkpoint id; default: the source run's latest
    tasks: list[TaskSpec] = Field(min_length=1)
    examples: dict[SplitName, int] = Field(default_factory=_default_examples)
    batch_size: int = Field(default=256, gt=0)
    store_path: Path | None = None  # default: <run_dir>/knowledge.db
    induce: bool = True
    induction_source: PairSource = "verified_outcomes"
    induction_max_depth: int = Field(default=2, ge=0, le=3)
    skill_policy: SkillPolicy = SkillPolicy()
    skill_validation_size: int = Field(default=200, gt=0)
    skill_test_size: int = Field(default=500, gt=0)

    @model_validator(mode="after")
    def _check(self) -> CollectParams:
        check_unique_ids(self.tasks)
        if self.checkpoint is not None and self.source_run is None:
            raise ValueError("checkpoint given without source_run")
        return self


def _file_digest(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:32] if path.is_file() else None


def load_source_model(
    source: Path, checkpoint: str | None, seed: int, device: torch.device
) -> tuple[SequenceModel, ModelRef]:
    run_dir = source / f"seed_{seed}" if (source / f"seed_{seed}").is_dir() else source
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = build_model(_model_config(cfg["params"]["model"]), VOCAB_SIZE).to(device)
    manifest, _ = CheckpointManager(run_dir / "checkpoints").load(
        model, checkpoint, restore_rng=False, verify=True
    )
    model.eval()
    ref = ModelRef(
        kind="neural",
        name=f"{cfg['name']}/{cfg['params']['model']['kind']}",
        checkpoint_id=manifest.id,
        weights_digest=weights_digest(model),
        source_run=str(run_dir),
        config_hash=manifest.config_hash,
        git_commit=manifest.git_commit,
    )
    return model, ref


def _model_config(raw: dict[str, Any]) -> Any:
    from pydantic import TypeAdapter

    from synapse.neural.models import ModelConfig

    return TypeAdapter(ModelConfig).validate_python(raw)


@register_experiment("collect")
class Collect(Experiment):
    Params = CollectParams

    def run(self, ctx: RunContext) -> dict[str, Any]:
        p = cast(CollectParams, ctx.params)
        dev = ctx.device
        model: SequenceModel | None = None
        if p.source_run is not None:
            model, model_ref = load_source_model(p.source_run, p.checkpoint, ctx.seed, dev)
            for spec in p.tasks:
                model.check_fits(*spec.max_lengths())
            ctx.logger.info("model %s, checkpoint %s", model_ref.name, model_ref.checkpoint_id)
        else:
            model_ref = ModelRef(kind="none", name="observation-only")

        store_path = p.store_path or ctx.run_dir / "knowledge.db"
        env_digest = _file_digest(ctx.run_dir / "env.json")
        validator = ExperienceValidator(p.tasks)
        kb = KnowledgeBase(store_path)
        summary: dict[str, Any] = {"model": model_ref.model_dump(), "store": str(store_path)}
        try:
            summary["collection"] = self._collect(
                ctx, p, model, model_ref, validator, kb, env_digest
            )
            stmts = derive_performance(kb.episodic.query(verification="verified"))
            for stmt, evidence in stmts:
                kb.semantic.assert_statement(stmt, evidence)
            summary["statements"] = len(stmts)
            if p.induce:
                summary["skills"] = self._skills(ctx, p, kb)
            summary["store_counts"] = kb.store.counts()
            summary["store_digest"] = kb.store.content_digest()
        finally:
            kb.close()
        return summary

    # ------------------------------------------------------------------ collection
    def _collect(
        self,
        ctx: RunContext,
        p: CollectParams,
        model: SequenceModel | None,
        model_ref: ModelRef,
        validator: ExperienceValidator,
        kb: KnowledgeBase,
        env_digest: str | None,
    ) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for spec in p.tasks:
            context = spec.model_dump(mode="json")
            for split in supported_splits(spec):
                n = p.examples.get(split, 0)
                if n <= 0:
                    continue
                examples = make_eval_set(spec, split, n, derive_seed(ctx.seed, "collect"))
                version = dataset_digest(examples)
                prov = Provenance(
                    run_id=ctx.run_id,
                    git_commit=ctx.git_commit,
                    config_hash=ctx.config_hash,
                    environment_digest=env_digest,
                    seed=ctx.seed,
                    dataset_version=version,
                )
                t0 = time.perf_counter()
                decoded = (
                    greedy_decode(
                        model,
                        [e.prompt for e in examples],
                        spec.max_lengths()[1],
                        ctx.device,
                        p.batch_size,
                    )
                    if model is not None
                    else None
                )
                per_example = (time.perf_counter() - t0) / len(examples)
                records = []
                for i, ex in enumerate(examples):
                    pred = decoded[i] if decoded is not None else None
                    raw = Experience(
                        task_id=spec.task_id,
                        family=spec.family,
                        split=split,
                        context=context,
                        input=ex.prompt,
                        prediction=pred.tokens if pred else None,
                        actions=("greedy_decode",) if pred else ("observe",),
                        confidence=pred.confidence if pred else None,
                        model=model_ref,
                        provenance=prov,
                        cost=Cost(
                            wall_time_s=per_example,
                            tokens=len(ex.prompt) + (len(pred.tokens) if pred else 0),
                            device=str(ctx.device),
                        ),
                    )
                    records.append(validator.validate(raw))
                rejected = [r for r in records if r.verification.status == "rejected"]
                if rejected:
                    raise RuntimeError(
                        f"{len(rejected)} records rejected for {spec.task_id}/{split}: "
                        f"{rejected[0].verification.issues}"
                    )
                new = kb.episodic.add(records)
                entry: dict[str, Any] = {"n": len(records), "new": new, "dataset": version}
                if model is not None:
                    greedy_em = sum(r.outcome == "success" for r in records) / len(records)
                    tf_em = evaluate(model, EvalSet(split, examples, ctx.device)).exact_match
                    if abs(greedy_em - tf_em) > 1e-9:
                        raise RuntimeError(
                            f"greedy ({greedy_em}) != teacher-forced ({tf_em}) exact match "
                            f"on {spec.task_id}/{split}"
                        )
                    entry["exact_match"] = greedy_em
                results[f"{split}/{spec.task_id}"] = entry
                ctx.logger.info("%s/%s: %s", split, spec.task_id, entry)
        return results

    # ------------------------------------------------------------------ skills
    def _skills(self, ctx: RunContext, p: CollectParams, kb: KnowledgeBase) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for spec in p.tasks:
            if spec.family not in STRING_FAMILIES:
                continue
            train_exps = kb.episodic.query(
                task_id=spec.task_id, split="train", verification="verified"
            )
            if not train_exps:
                continue
            res = induce_string_skill(
                train_exps, max_depth=p.induction_max_depth, source=p.induction_source
            )
            val = make_eval_set(
                spec, "val", p.skill_validation_size, derive_seed(ctx.seed, "skill_val")
            )
            test = make_eval_set(
                spec, "test", p.skill_test_size, derive_seed(ctx.seed, "skill_test")
            )
            entry: dict[str, Any] = {
                "n_pairs": res.n_pairs,
                "programs_searched": res.programs_searched,
                "consistent": [" then ".join(s) or "identity" for s in res.consistent],
                "skills": [],
            }
            approved_one = False
            for cand in res.candidates:
                skill = kb.skills.propose(cand, res.evidence)
                record = evaluate_skill(skill, val, "val")
                skill = kb.skills.validate(skill.id, record, p.skill_policy)
                if skill.status == "validated":
                    if approved_one:
                        skill = kb.skills.reject(
                            skill.id, "redundant: an earlier equivalent candidate was approved"
                        )
                    else:
                        skill = kb.skills.approve(
                            skill.id, "validated under policy; first in canonical order"
                        )
                        approved_one = True
                info: dict[str, Any] = {
                    "id": skill.id,
                    "name": skill.name,
                    "status": skill.status,
                    "val": f"{record.passed}/{record.n}",
                }
                if skill.status == "approved":  # reported only, never used for decisions
                    t = evaluate_skill(skill, test, "test")
                    info["test"] = f"{t.passed}/{t.n}"
                    info["test_accuracy"] = t.accuracy
                    if "length" in spec.variants():
                        tl = make_eval_set(
                            spec,
                            "test_length",
                            p.skill_test_size,
                            derive_seed(ctx.seed, "skill_test"),
                        )
                        info["test_length_accuracy"] = evaluate_skill(
                            skill, tl, "test_length"
                        ).accuracy
                entry["skills"].append(info)
            out[spec.task_id] = entry
            ctx.logger.info("skills %s: %s", spec.task_id, entry["skills"])
        return out
