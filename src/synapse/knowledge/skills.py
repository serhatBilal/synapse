"""Skill library: versioned, testable skills and their lifecycle (spec sections 6.5-6.6).

Lifecycle, enforced here::

    candidate --validate--> validated --approve--> approved --deprecate--> deprecated
        |                       |                     |
        +------reject-----> rejected <----reject------+ (only validated -> rejected)
    approved --reverify(pass)--> approved     approved --reverify(fail)--> deprecated
    any non-candidate --revise--> candidate (new procedure, next version)

Every transition writes a new immutable version and a ``skill_events`` row with the action,
the reason and the evidence, so a skill's full history stays queryable. ``validate`` and
``reverify`` require a ``ValidationRecord`` produced by the evaluation engine
(``synapse.evaluation.skill_eval``); a skill never becomes validated on its own say-so.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field

from synapse.core.config import StrictModel
from synapse.experience.records import content_id, now_iso
from synapse.knowledge.programs import StringProgram
from synapse.knowledge.store import KnowledgeStore

SkillStatus = Literal["candidate", "validated", "approved", "rejected", "deprecated"]
Action = Literal["propose", "validate", "approve", "reject", "deprecate", "reverify", "revise"]
VerificationState = Literal["never", "passed", "failed"]

# (from_status, action) -> to_status; reverify's target depends on the result.
TRANSITIONS: dict[tuple[SkillStatus, Action], SkillStatus] = {
    ("candidate", "validate"): "validated",
    ("candidate", "reject"): "rejected",
    ("validated", "approve"): "approved",
    ("validated", "reject"): "rejected",
    ("approved", "deprecate"): "deprecated",
}
REVISABLE: tuple[SkillStatus, ...] = ("validated", "approved", "rejected", "deprecated")


class LifecycleError(RuntimeError):
    pass


class FailureCase(StrictModel):
    input: tuple[int, ...]
    expected: tuple[int, ...]
    produced: tuple[int, ...] | None  # None: the procedure raised
    error: str | None = None


class ValidationRecord(StrictModel):
    """Result of running a skill on a frozen example set (produced by the evaluation engine)."""

    split: str
    task_id: str
    n: int = Field(gt=0)
    passed: int = Field(ge=0)
    interval: tuple[float, float]
    dataset_version: str
    evaluator: str
    failures: tuple[FailureCase, ...] = ()  # up to a configured number of examples

    @property
    def accuracy(self) -> float:
        return self.passed / self.n


class SkillProvenance(StrictModel):
    induced_by: str  # e.g. "enumerative-string/1"
    source: str  # which experiences were used, e.g. "verified_outcomes"
    evidence_count: int = Field(ge=0)
    alternatives: int = Field(default=0, ge=0)  # other programs consistent with the evidence
    runs: tuple[str, ...] = ()


class Skill(StrictModel):
    id: str = ""
    version: int = 0
    name: str
    description: str
    status: SkillStatus = "candidate"
    preconditions: tuple[str, ...]
    applicability: dict[str, Any]  # e.g. {"task_ids": [...], "alphabet": 16, "lengths": [4, 8]}
    required_inputs: str
    procedure: StringProgram
    expected_outputs: str
    validation_tests: tuple[ValidationRecord, ...] = ()
    known_failures: tuple[FailureCase, ...] = ()
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    provenance: SkillProvenance
    last_verification: VerificationState = "never"
    created_at: str = Field(default_factory=now_iso)

    @property
    def node(self) -> str:
        return f"skill:{self.id}@{self.version}"


class SkillPolicy(StrictModel):
    """Transparent approval rule: all thresholds are explicit and recorded with each decision."""

    min_examples: int = Field(default=100, gt=0)
    min_accuracy: float = Field(default=1.0, gt=0.0, le=1.0)

    def passes(self, record: ValidationRecord) -> bool:
        return record.n >= self.min_examples and record.accuracy >= self.min_accuracy


class SkillLibrary:
    TABLE = "skills"

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ lifecycle
    def propose(self, skill: Skill, evidence: Sequence[str]) -> Skill:
        sid = content_id(
            {"name": skill.name, "procedure": skill.procedure.model_dump(mode="json")}, 24
        )
        if self.store.latest_version(self.TABLE, sid) is not None:
            raise LifecycleError(f"skill {skill.name!r} already exists ({sid}); use revise")
        new = skill.model_copy(
            update={"id": sid, "version": 1, "status": "candidate", "created_at": now_iso()}
        )
        self._write(new, None, "propose", "proposed by inducer", evidence, "induced_from")
        return new

    def validate(self, skill_id: str, record: ValidationRecord, policy: SkillPolicy) -> Skill:
        """candidate -> validated if ``policy`` passes, else -> rejected."""
        cur = self._require(skill_id)
        passed = policy.passes(record)
        action: Action = "validate" if passed else "reject"
        reason = (
            f"validation on {record.split}: {record.passed}/{record.n} "
            f"(policy: n>={policy.min_examples}, acc>={policy.min_accuracy})"
        )
        return self._transition(cur, action, reason, record=record)

    def approve(self, skill_id: str, reason: str) -> Skill:
        return self._transition(self._require(skill_id), "approve", reason)

    def reject(self, skill_id: str, reason: str) -> Skill:
        return self._transition(self._require(skill_id), "reject", reason)

    def deprecate(self, skill_id: str, reason: str) -> Skill:
        return self._transition(self._require(skill_id), "deprecate", reason)

    def reverify(self, skill_id: str, record: ValidationRecord, policy: SkillPolicy) -> Skill:
        """Re-test an approved skill; failure deprecates it."""
        cur = self._require(skill_id)
        if cur.status != "approved":
            raise LifecycleError(f"reverify needs an approved skill, {skill_id} is {cur.status}")
        ok = policy.passes(record)
        reason = f"re-verification on {record.split}: {record.passed}/{record.n}"
        return self._transition(
            cur, "reverify", reason, record=record, to="approved" if ok else "deprecated"
        )

    def revise(self, skill_id: str, procedure: StringProgram, reason: str) -> Skill:
        cur = self._require(skill_id)
        if cur.status not in REVISABLE:
            raise LifecycleError(f"cannot revise a {cur.status} skill")
        new = cur.model_copy(
            update={
                "version": cur.version + 1,
                "status": "candidate",
                "procedure": procedure,
                "description": f"{cur.description} (revised: {reason})",
                "last_verification": "never",
                "confidence": None,
                "created_at": now_iso(),
            }
        )
        self._write(new, cur, "revise", reason, [cur.node], "revises")
        return new

    # ------------------------------------------------------------------ queries
    def get(self, skill_id: str, version: int | None = None) -> Skill | None:
        raw = self.store.get_version(self.TABLE, skill_id, version)
        return None if raw is None else Skill.model_validate_json(raw)

    def history(self, skill_id: str) -> list[Skill]:
        return [Skill.model_validate_json(r) for r in self.store.history(self.TABLE, skill_id)]

    def current(self, status: SkillStatus | None = None) -> list[Skill]:
        return [Skill.model_validate_json(r) for r in self.store.current(self.TABLE, status)]

    def for_task(self, task_id: str, status: SkillStatus | None = "approved") -> list[Skill]:
        return [s for s in self.current(status) if task_id in s.applicability.get("task_ids", [])]

    def events(self, skill_id: str) -> list[dict[str, Any]]:
        rows = self.store.execute(
            "SELECT from_version, to_version, action, from_status, to_status, reason, evidence, "
            "created_at FROM skill_events WHERE skill_id=? ORDER BY seq",
            (skill_id,),
        ).fetchall()
        keys = (
            "from_version",
            "to_version",
            "action",
            "from_status",
            "to_status",
            "reason",
            "evidence",
            "created_at",
        )
        out = [dict(zip(keys, r, strict=True)) for r in rows]
        for e in out:
            e["evidence"] = json.loads(e["evidence"])
        return out

    # ------------------------------------------------------------------ internals
    def _require(self, skill_id: str) -> Skill:
        cur = self.get(skill_id)
        if cur is None:
            raise KeyError(f"no skill {skill_id!r}")
        return cur

    def _transition(
        self,
        cur: Skill,
        action: Action,
        reason: str,
        *,
        record: ValidationRecord | None = None,
        to: SkillStatus | None = None,
    ) -> Skill:
        target = to if action == "reverify" else TRANSITIONS.get((cur.status, action))
        if target is None:
            raise LifecycleError(f"{action!r} is not allowed from {cur.status!r}")
        update: dict[str, Any] = {
            "version": cur.version + 1,
            "status": target,
            "created_at": now_iso(),
        }
        evidence: list[str] = [cur.node]
        if record is not None:
            ok = action == "validate" or (action == "reverify" and target == "approved")
            update["validation_tests"] = (*cur.validation_tests, record)
            update["known_failures"] = (*cur.known_failures, *record.failures)
            update["last_verification"] = "passed" if ok else "failed"
            update["confidence"] = record.interval[0]  # Wilson lower bound on validation
            evidence.append(f"dataset:{record.dataset_version}")
        new = cur.model_copy(update=update)
        self._write(new, cur, action, reason, evidence, "follows")
        return new

    def _write(
        self,
        new: Skill,
        prev: Skill | None,
        action: Action,
        reason: str,
        evidence: Sequence[str],
        relation: str,
    ) -> None:
        edges = [(new.node, relation, e) for e in evidence]
        with self.store.transaction():
            self.store.insert_version(
                self.TABLE, new.id, new.version, new.status, new.name, new.model_dump_json()
            )
            self.store.execute(
                "INSERT INTO skill_events (skill_id, from_version, to_version, action, "
                "from_status, to_status, reason, evidence, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    new.id,
                    None if prev is None else prev.version,
                    new.version,
                    action,
                    None if prev is None else prev.status,
                    new.status,
                    reason,
                    json.dumps(list(evidence)),
                    now_iso(),
                ),
            )
            self.store.add_edges(edges)
