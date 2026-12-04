"""The hybrid learning controller (spec sections 4.3 and 6.7; Phase 4).

The controller sits between the external learning system (episodic memory, skills) and the
internal one (a ``Learner``). It decides, by the explicit rules of ``ControllerPolicy``:

==============  ==========================================================================
``screen``      STORE verified experiences (admitting them for learning) or REJECT records
                that failed validation, and quarantine whole batches whose reliability is
                below the policy minimum
``consider_skill``  EXTRACT candidate skills from admitted train-split evidence, or UPDATE
                (re-verify, and if it fails deprecate and re-induce) an approved skill
``decide_adaptation``  ADAPT when the evidence is sufficient and the model is below target
``review``      after an adaptation attempt: CONSOLIDATE (accept; protect the task) or
                ROLLBACK (restore the pre-update state, verified bit-identical)
==============  ==========================================================================

Rules about data:

* learning reads only experiences a STORE decision admitted, from the **train** split;
* decisions measure models on **val** sets only; a measurement from any other split raises
  ``LeakageError`` (test results are for reports, never for decisions);
* the controller keeps no hidden state: the protected set and the strategies that caused harm
  are recomputed from the decision log, so the log alone explains every later decision.

A decision is written once the facts it records are known; ADAPT is written before training,
its review (CONSOLIDATE/ROLLBACK) after, and refers back to it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from synapse.controller.decisions import (
    Assessment,
    Criterion,
    Decision,
    DecisionLog,
    Measurement,
)
from synapse.controller.learner import AdaptPlan
from synapse.controller.policy import ControllerPolicy, Strategy
from synapse.evaluation.skill_eval import evaluate_skill
from synapse.experience.records import Experience, ModelRef
from synapse.knowledge.base import KnowledgeBase
from synapse.knowledge.induction import STRING_FAMILIES, LeakageError, induce_string_skill
from synapse.knowledge.skills import LifecycleError, Skill, ValidationRecord
from synapse.tasks.data import Example, assign_split
from synapse.tasks.families import ComposeTask, TaskSpec, TransformTask

CONTROLLER_VERSION = "controller/1"


def task_node(task_id: str) -> str:
    return f"task:{task_id}"


def _components(spec: TaskSpec) -> set[str]:
    if isinstance(spec, TransformTask):
        return {spec.op}
    if isinstance(spec, ComposeTask):
        return {spec.outer, spec.inner}
    return {f"{spec.family}:{getattr(spec, 'rule', '')}"}


def as_examples(experiences: Sequence[Experience]) -> list[Example]:
    """Training examples from verified experiences: input and the verified correct output."""
    out = []
    for e in experiences:
        if not e.is_verified or e.verification.expected is None:
            raise ValueError(f"experience {e.id} is not verified")
        out.append(Example(e.task_id, e.input, e.verification.expected))
    return out


class LearningController:
    def __init__(
        self, kb: KnowledgeBase, policy: ControllerPolicy, specs: Sequence[TaskSpec]
    ) -> None:
        self.kb = kb
        self.policy = policy
        self.specs: Mapping[str, TaskSpec] = {s.task_id: s for s in specs}
        self.log = DecisionLog(kb.store)

    # ================================================================== state from the log
    def protected(self) -> dict[str, float]:
        """Consolidated tasks -> val exact match at consolidation (latest consolidation wins)."""
        out: dict[str, float] = {}
        for d in self.log.all("CONSOLIDATE"):
            out[d.measurements["task_id"]] = float(d.measurements["after"]["rate"])
        return out

    def harmful_strategies(self) -> set[str]:
        return {
            d.measurements["plan"]["strategy"]
            for d in self.log.all("ROLLBACK")
            if d.rule == "rollback/protected-harm"
        }

    def eligible(self, task_id: str, split: str = "train") -> list[Experience]:
        """Verified experiences of ``task_id`` that a STORE decision admitted and no decision
        rejected; ordered by id."""
        exps = self.kb.episodic.query(task_id=task_id, split=split, verification="verified")
        nodes = [e.node for e in exps]
        admitted = self.log.admitted(nodes)
        rejected = self._rejected(nodes)
        return [e for e in exps if e.node in admitted and e.node not in rejected]

    def _rejected(self, nodes: Sequence[str]) -> set[str]:
        rows = self.kb.store.execute(
            "SELECT DISTINCT dst FROM edges WHERE relation='rejects'"
        ).fetchall()
        return {str(r[0]) for r in rows} & set(nodes)

    # ================================================================== STORE / REJECT
    def screen(self, records: Sequence[Experience], source: str) -> list[Decision]:
        """Store ``records`` in episodic memory and decide, per (task, split) batch, which of
        them may be used for learning."""
        groups: dict[tuple[str, str], list[Experience]] = defaultdict(list)
        for r in records:
            groups[(r.task_id, r.split)].append(r)
        out: list[Decision] = []
        for (task_id, split), batch in sorted(groups.items()):
            known = {e.id for e in self.kb.episodic.query(task_id=task_id, split=split)}
            new = sum(1 for e in batch if e.id not in known)
            self.kb.episodic.add(batch)
            verified = [e for e in batch if e.is_verified]
            bad = [e for e in batch if not e.is_verified]
            n = len(batch)
            reliability = len(verified) / n
            meas: dict[str, Any] = {
                "task_id": task_id,
                "split": split,
                "source": source,
                "n": n,
                "new": new,
                "verified": len(verified),
                "not_verified": len(bad),
                "reliability": reliability,
                "min_batch_reliability": self.policy.min_batch_reliability,
            }
            subject = task_node(task_id)
            if bad:
                issues: dict[str, int] = defaultdict(int)
                for e in bad:
                    for i in e.verification.issues or (e.verification.status,):
                        issues[i.split(":")[0]] += 1
                top = ", ".join(f"{k} ({v})" for k, v in sorted(issues.items()))
                out.append(
                    self._record(
                        "REJECT",
                        subject,
                        "reject/failed-validation",
                        f"{len(bad)} of {n} {split} records from {source} failed validation "
                        f"({top}); kept as observations, never used for learning",
                        measurements={**meas, "issues": dict(issues)},
                        evidence=[e.node for e in bad],
                        rejects=[e.node for e in bad],
                    )
                )
            if not verified:
                continue
            if reliability < self.policy.min_batch_reliability:
                out.append(
                    self._record(
                        "REJECT",
                        subject,
                        "reject/unreliable-batch",
                        f"batch reliability {reliability:.3f} < "
                        f"{self.policy.min_batch_reliability}: the {len(verified)} verified "
                        f"records of this batch are quarantined as well",
                        measurements=meas,
                        evidence=[e.node for e in batch],
                        rejects=[e.node for e in verified],
                    )
                )
            else:
                out.append(
                    self._record(
                        "STORE",
                        subject,
                        "store/verified",
                        f"{len(verified)} verified {split} records from {source} admitted "
                        f"({new} new; batch reliability {reliability:.3f})",
                        measurements=meas,
                        evidence=[e.node for e in verified],
                        admits=[e.node for e in verified],
                    )
                )
        return out

    # ================================================================== EXTRACT / UPDATE
    def consider_skill(self, spec: TaskSpec, val: Sequence[Example]) -> Decision:
        """EXTRACT or UPDATE a skill for ``spec`` (validation on ``val``, a val-split set)."""
        self._check_val_examples(spec, val)
        subject = task_node(spec.task_id)
        evidence = self.eligible(spec.task_id)
        if spec.family not in STRING_FAMILIES:
            return self._record(
                "STORE",
                subject,
                "skill/no-inducer",
                f"no skill extraction: there is no inducer for the {spec.family!r} family yet",
                measurements={"task_id": spec.task_id, "evidence": len(evidence)},
            )
        approved = self.kb.skills.for_task(spec.task_id, "approved")
        if approved:
            return self._update(spec, approved[0], evidence, val)
        if len(evidence) < self.policy.min_skill_evidence:
            return self._record(
                "STORE",
                subject,
                "skill/insufficient-evidence",
                f"{len(evidence)} admitted train experiences < "
                f"{self.policy.min_skill_evidence} required for extraction",
                measurements={"task_id": spec.task_id, "evidence": len(evidence)},
            )
        last = [d for d in self.log.all("EXTRACT") if d.measurements.get("task_id") == spec.task_id]
        if last and last[-1].evidence_count >= len(evidence):
            return self._record(
                "STORE",
                subject,
                "skill/no-new-evidence",
                "an earlier extraction used the same evidence and approved nothing; not repeated",
                measurements={"task_id": spec.task_id, "evidence": len(evidence)},
            )
        return self._extract(spec, evidence, val, "extract/no-approved-skill")

    def _extract(
        self,
        spec: TaskSpec,
        evidence: Sequence[Experience],
        val: Sequence[Example],
        rule: str,
        refers_to: tuple[str, ...] = (),
    ) -> Decision:
        res = induce_string_skill(evidence, source="verified_outcomes")
        results: list[dict[str, Any]] = []
        produced: list[str] = []
        approved_one = False
        for cand in res.candidates:
            try:
                skill = self.kb.skills.propose(cand, res.evidence)
            except LifecycleError:
                existing = [
                    s
                    for s in self.kb.skills.current()
                    if s.procedure == cand.procedure and s.name == cand.name
                ]
                if not existing or existing[0].status not in ("deprecated", "rejected"):
                    continue
                skill = self.kb.skills.revise(
                    existing[0].id, cand.procedure, "re-induced from new evidence"
                )
            record = evaluate_skill(skill, val, "val")
            skill = self.kb.skills.validate(skill.id, record, self.policy.skill)
            if skill.status == "validated":
                if approved_one:
                    skill = self.kb.skills.reject(skill.id, "redundant: an equivalent was approved")
                else:
                    skill = self.kb.skills.approve(
                        skill.id, f"validated under policy {self.policy.label}"
                    )
                    approved_one = True
            produced.append(skill.node)
            results.append(
                {
                    "skill": skill.node,
                    "name": skill.name,
                    "status": skill.status,
                    "val": f"{record.passed}/{record.n}",
                }
            )
        summary = ", ".join(f"{r['name']} -> {r['status']} ({r['val']})" for r in results)
        return self._record(
            "EXTRACT",
            task_node(spec.task_id),
            rule,
            f"induced {len(res.candidates)} candidate(s) from {res.n_pairs} admitted train "
            f"experiences ({res.programs_searched} programs searched)"
            + (f": {summary}" if summary else "; none consistent with the evidence"),
            measurements={
                "task_id": spec.task_id,
                "evidence": len(evidence),
                "programs_searched": res.programs_searched,
                "candidates": results,
                "approved": approved_one,
            },
            evidence=[e.node for e in evidence],
            refers_to=refers_to,
            extra_edges=[("produced", n) for n in produced],
        )

    def _update(
        self,
        spec: TaskSpec,
        skill: Skill,
        evidence: Sequence[Experience],
        val: Sequence[Example],
    ) -> Decision:
        """Re-verify an approved skill on fresh val examples and on all admitted evidence."""
        val_rec = evaluate_skill(skill, val, "val")
        ev_rec = evaluate_skill(skill, as_examples(evidence), "train") if evidence else None
        worst: ValidationRecord = val_rec
        if ev_rec is not None and ev_rec.accuracy < val_rec.accuracy:
            worst = ev_rec
        updated = self.kb.skills.reverify(skill.id, worst, self.policy.skill)
        meas: dict[str, Any] = {
            "task_id": spec.task_id,
            "skill": skill.node,
            "val": f"{val_rec.passed}/{val_rec.n}",
            "evidence": None if ev_rec is None else f"{ev_rec.passed}/{ev_rec.n}",
            "status_after": updated.status,
        }
        if updated.status == "approved":
            return self._record(
                "UPDATE",
                updated.node,
                "update/reverified",
                f"approved skill {skill.name} re-verified: val {meas['val']}, consistent "
                f"with admitted evidence {meas['evidence']}; kept",
                measurements=meas,
                evidence=[e.node for e in evidence],
            )
        dec = self._record(
            "UPDATE",
            updated.node,
            "update/deprecated",
            f"skill {skill.name} failed re-verification (val {meas['val']}, evidence "
            f"{meas['evidence']}); deprecated",
            measurements=meas,
            evidence=[e.node for e in evidence],
        )
        if len(evidence) >= self.policy.min_skill_evidence:
            return self._extract(spec, evidence, val, "extract/after-deprecation", (dec.id,))
        return dec

    # ================================================================== ADAPT
    def assess(
        self,
        spec: TaskSpec,
        val: Measurement,
        steps: int,
    ) -> Assessment:
        self._check_val(val)
        task_id = spec.task_id
        evidence = self.eligible(task_id)
        all_stored = self.kb.episodic.query(task_id=task_id)
        n_ev = len(evidence)
        failures = sum(1 for e in evidence if e.verification.passed is False)
        attempts = sum(1 for e in evidence if e.verification.passed is not None)
        distinct = len({e.input for e in evidence})
        lengths = sorted({len(e.input) for e in evidence})
        reliability = n_ev / max(1, sum(1 for e in all_stored if e.split == "train"))
        mine = _components(spec)
        sharing = sorted(t for t, s in self.specs.items() if t != task_id and _components(s) & mine)
        protected = self.protected()
        harmful = self.harmful_strategies()
        gap = max(0.0, self.policy.target_accuracy - val.rate)
        return Assessment(
            novelty=Criterion(
                value=failures / attempts if attempts else None,
                basis=f"share of admitted train experiences the producing model got wrong "
                f"({failures}/{attempts})",
            ),
            reliability=Criterion(
                value=reliability,
                basis=f"admitted verified / stored train records ({n_ev}/"
                f"{sum(1 for e in all_stored if e.split == 'train')})",
            ),
            repeatability=Criterion(
                value=float(n_ev),
                basis=f"independent verified observations of the task (needs >= "
                f"{self.policy.min_train_evidence})",
            ),
            generalization=Criterion(
                value=distinct / n_ev if n_ev else None,
                basis=f"{distinct} distinct inputs, prompt lengths "
                f"{lengths[0] if lengths else '-'}..{lengths[-1] if lengths else '-'}; "
                "validation on unseen val inputs decides acceptance",
            ),
            transfer=Criterion(
                value=float(len(sharing)),
                basis="other known tasks sharing a component: " + (", ".join(sharing) or "none"),
            ),
            interference_risk=Criterion(
                value=float(len(protected)),
                basis=f"protected tasks sharing all parameters: "
                f"{', '.join(sorted(protected)) or 'none'}; strategies that harmed them "
                f"before: {', '.join(sorted(harmful)) or 'none'}",
            ),
            cost=Criterion(
                value=float(steps),
                basis=f"optimisation steps per attempt (event budget "
                f"{self.policy.max_steps_per_event})",
            ),
            expected_value=Criterion(
                value=gap * reliability,
                basis=f"(target {self.policy.target_accuracy} - val {val.rate:.3f}) x "
                f"reliability {reliability:.3f}",
            ),
        )

    def decide_adaptation(self, spec: TaskSpec, val: Measurement) -> Decision:
        self._check_val(val)
        p = self.policy
        a = self.assess(spec, val, p.steps_per_attempt)
        subject = task_node(spec.task_id)
        n_ev = int(a.repeatability.value or 0)
        ev_value = a.expected_value.value or 0.0
        has_skill = bool(self.kb.skills.for_task(spec.task_id, "approved"))
        meas: dict[str, Any] = {
            "task_id": spec.task_id,
            "val": val.model_dump(),
            "skill_available": has_skill,
        }
        rules: list[tuple[bool, str, str]] = [
            (
                n_ev < p.min_train_evidence,
                "adapt/insufficient-evidence",
                f"{n_ev} admitted train experiences < {p.min_train_evidence}",
            ),
            (
                val.rate >= p.target_accuracy,
                "adapt/already-competent",
                f"val exact match {val.rate:.3f} >= target {p.target_accuracy}",
            ),
            (
                has_skill and not p.adapt_when_skill_available,
                "adapt/skill-covers",
                "an approved skill covers the task and the policy does not adapt then",
            ),
            (
                ev_value < p.min_expected_value,
                "adapt/low-value",
                f"expected value {ev_value:.3f} < {p.min_expected_value}",
            ),
        ]
        for fired, rule, why in rules:
            if fired:
                return self._record(
                    "STORE",
                    subject,
                    rule,
                    f"no parameter update: {why}; experience stays in memory",
                    assessment=a,
                    measurements=meas,
                )
        ladder = self.strategies()
        meas["strategies"] = list(ladder)
        return self._record(
            "ADAPT",
            subject,
            "adapt/below-target",
            f"val exact match {val.rate:.3f} < target {p.target_accuracy} with {n_ev} admitted "
            f"train experiences (expected value {ev_value:.3f}); strategies in order: "
            f"{', '.join(ladder)}",
            assessment=a,
            measurements=meas,
        )

    def strategies(self) -> list[Strategy]:
        """Strategies to try, in policy order. ``replay`` needs protected tasks to rehearse;
        a strategy that harmed protected tasks before is skipped if the policy says so."""
        protected = self.protected()
        harmful = self.harmful_strategies() if self.policy.skip_harmful_strategies else set()
        out: list[Strategy] = []
        for s in self.policy.strategies:
            if s == "replay" and not protected:
                continue
            if s in harmful and protected:
                continue
            out.append(s)
        if not out:  # every strategy was skipped: fall back to the last one in the policy
            out.append(self.policy.strategies[-1])
        return out

    def plan(self, adapt: Decision, strategy: Strategy, attempt: int) -> AdaptPlan | None:
        """Plan attempt ``attempt`` (from 1); ``None`` if it would exceed the cost budget."""
        if adapt.type != "ADAPT":
            raise ValueError("plan() needs an ADAPT decision")
        p = self.policy
        if attempt * p.steps_per_attempt > p.max_steps_per_event:
            return None
        protected = sorted(self.protected())
        return AdaptPlan(
            task_id=adapt.measurements["task_id"],
            strategy=strategy,
            steps=p.steps_per_attempt,
            attempt=attempt,
            replay_fraction=p.replay_fraction,
            rehearsal_tasks=tuple(protected) if strategy == "replay" else (),
        )

    def training_data(self, plan: AdaptPlan) -> tuple[list[Example], list[Example]]:
        """Admitted train-split evidence for the target task and for rehearsal."""
        train = as_examples(self.eligible(plan.task_id))
        rehearsal: list[Example] = []
        for t in plan.rehearsal_tasks:
            rehearsal += as_examples(self.eligible(t))
        for ex in (*train, *rehearsal):
            if assign_split(ex.task_id, ex.prompt) != "train":
                raise LeakageError(f"non-train example offered for adaptation: {ex.task_id}")
        return train, rehearsal

    # ================================================================== CONSOLIDATE / ROLLBACK
    def review(
        self,
        adapt: Decision,
        plan: AdaptPlan,
        before: Mapping[str, Measurement],
        after: Mapping[str, Measurement],
        pre: ModelRef,
        candidate: ModelRef,
        restore: Callable[[ModelRef], ModelRef],
        report: Mapping[str, Any] | None = None,
    ) -> Decision:
        """Accept (CONSOLIDATE) or undo (ROLLBACK) an adaptation attempt.

        ``before``/``after``: val measurements of the target and every protected task on the
        same example sets. ``restore`` loads ``pre`` and returns the loaded identity, which
        must equal ``pre`` (bit-identical weights)."""
        p = self.policy
        target = plan.task_id
        protected = self.protected()
        needed = {target, *protected}
        for name, ms in (("before", before), ("after", after)):
            missing = needed - set(ms)
            if missing:
                raise ValueError(f"review: {name} lacks measurements for {sorted(missing)}")
            for m in ms.values():
                self._check_val(m)
        for t in needed:
            if before[t].dataset_version != after[t].dataset_version:
                raise ValueError(f"review: {t} measured on different sets before/after")
        gain = after[target].rate - before[target].rate
        drops = {t: before[t].rate - after[t].rate for t in sorted(protected) if t != target}
        harmed = {t: d for t, d in drops.items() if d > p.protected_tolerance}
        meas: dict[str, Any] = {
            "task_id": target,
            "plan": plan.model_dump(),
            "before": {t: m.model_dump() | {"rate": m.rate} for t, m in before.items()},
            "after": after[target].model_dump() | {"rate": after[target].rate},
            "after_all": {t: m.model_dump() | {"rate": m.rate} for t, m in after.items()},
            "gain": gain,
            "drops": drops,
            "min_gain": p.min_gain,
            "protected_tolerance": p.protected_tolerance,
            "pre": pre.node,
            "candidate": candidate.node,
        }
        if report:
            meas["report"] = {k: v for k, v in report.items() if k != "wall_time_s"}
        timing = (
            {"train_s": float(report["wall_time_s"])} if report and "wall_time_s" in report else {}
        )
        evidence = [pre.node, candidate.node]
        if harmed or gain < p.min_gain:
            restored = restore(pre)
            if restored.weights_digest != pre.weights_digest:
                raise RuntimeError(
                    f"rollback failed: restored {restored.weights_digest} != {pre.weights_digest}"
                )
            meas["restored"] = restored.node
            if harmed:
                rule = "rollback/protected-harm"
                why = "protected tasks dropped beyond tolerance " + ", ".join(
                    f"{t} -{d:.3f}" for t, d in harmed.items()
                )
            else:
                rule = "rollback/no-gain"
                why = f"gain on {target} {gain:+.3f} < {p.min_gain}"
            return self._record(
                "ROLLBACK",
                candidate.node,
                rule,
                f"attempt {plan.attempt} ({plan.strategy}) on {target} undone: {why}; restored "
                f"{pre.node} (weights digest verified)",
                measurements=meas,
                evidence=evidence,
                refers_to=(adapt.id,),
                extra_edges=[("restores", pre.node)],
                timing=timing,
            )
        return self._record(
            "CONSOLIDATE",
            candidate.node,
            "consolidate/accepted",
            f"attempt {plan.attempt} ({plan.strategy}) on {target} accepted: val "
            f"{before[target].rate:.3f} -> {after[target].rate:.3f}"
            + (
                "; protected drops within tolerance: "
                + ", ".join(f"{t} {0.0 - d + 0.0:+.3f}" for t, d in drops.items())
                if drops
                else ""
            )
            + f"; {target} is now protected and its admitted experience is a rehearsal source",
            measurements=meas,
            evidence=evidence,
            refers_to=(adapt.id,),
            extra_edges=[("consolidates", candidate.node)],
            timing=timing,
        )

    def record_unconditional(
        self,
        task_id: str,
        plan: AdaptPlan,
        before: Measurement,
        after: Measurement,
        pre: ModelRef,
        candidate: ModelRef,
        report: Mapping[str, Any],
    ) -> Decision:
        """Record an update made *without* the controller's rules (baselines): type ADAPT,
        rule ``baseline/unconditional``. No review follows; the update is kept."""
        self._check_val(before)
        self._check_val(after)
        return self._record(
            "ADAPT",
            candidate.node,
            "baseline/unconditional",
            f"uncontrolled {plan.strategy} update on {task_id} (kept without review): val "
            f"{before.rate:.3f} -> {after.rate:.3f}",
            measurements={
                "task_id": task_id,
                "plan": plan.model_dump(),
                "before": before.model_dump() | {"rate": before.rate},
                "after": after.model_dump() | {"rate": after.rate},
                "report": {k: v for k, v in report.items() if k != "wall_time_s"},
                "pre": pre.node,
            },
            evidence=[pre.node, candidate.node],
            timing={"train_s": float(report.get("wall_time_s", 0.0))},
        )

    # ================================================================== internals
    def measurement(
        self, task_id: str, split: str, k: int, examples: Sequence[Example], model: ModelRef
    ) -> Measurement:
        from synapse.tasks.data import dataset_digest

        m = Measurement(
            task_id=task_id,
            split=split,
            k=k,
            n=len(examples),
            dataset_version=dataset_digest(examples),
            model_node=model.node,
        )
        self._check_val(m)
        return m

    @staticmethod
    def _check_val(m: Measurement) -> None:
        if m.split != "val":
            raise LeakageError(f"decisions use val measurements only, got {m.split!r}")

    @staticmethod
    def _check_val_examples(spec: TaskSpec, examples: Sequence[Example]) -> None:
        for ex in examples:
            if ex.task_id != spec.task_id or assign_split(ex.task_id, ex.prompt) != "val":
                raise LeakageError("skill decisions validate on val-split examples only")

    def _record(
        self,
        type_: Any,
        subject: str,
        rule: str,
        explanation: str,
        *,
        assessment: Assessment | None = None,
        measurements: dict[str, Any] | None = None,
        evidence: Sequence[str] = (),
        admits: Sequence[str] = (),
        rejects: Sequence[str] = (),
        refers_to: tuple[str, ...] = (),
        extra_edges: Sequence[tuple[str, str]] = (),
        timing: dict[str, float] | None = None,
    ) -> Decision:
        d = Decision(
            type=type_,
            subject=subject,
            rule=rule,
            explanation=explanation,
            policy=self.policy.label,
            assessment=assessment,
            measurements=measurements or {},
            refers_to=refers_to,
            timing=timing or {},
        )
        return self.log.record(d, evidence, admits=admits, rejects=rejects, extra_edges=extra_edges)
