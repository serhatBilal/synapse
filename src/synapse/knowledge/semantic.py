"""Semantic memory: reusable statements derived from experience (spec section 6.5).

A statement is ``(subject, predicate, value)`` with an epistemic status, confidence, the rule
that derived it and evidence edges to experiences. Its id is fixed by ``(kind, subject,
predicate)``; a changed value or status is a new version that supersedes the previous one.

Integrity rule (spec section 6.4: never turn a hypothesis into verified knowledge without
validation): a ``verified`` statement must cite evidence, and every cited experience must be
present in episodic memory with ``verification == "verified"``.

Derivation rules in this module:

* ``derive_performance``: "model M has exact match k/n on task T, split S", from verified
  attempts, with a Wilson 95% interval. Version ``performance/1``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, Literal

from pydantic import Field

from synapse.core.config import StrictModel
from synapse.evaluation.metrics import wilson_interval
from synapse.experience.records import Experience, content_id, now_iso
from synapse.knowledge.store import KnowledgeStore

StatementKind = Literal["performance", "rule", "relation", "fact"]
StatementStatus = Literal["hypothesis", "verified", "refuted", "deprecated"]

PERFORMANCE_RULE = "performance/1"


class Statement(StrictModel):
    id: str = ""
    version: int = 0
    kind: StatementKind
    subject: str
    predicate: str
    value: Any
    status: StatementStatus
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    interval: tuple[float, float] | None = None
    derived_by: str
    evidence_count: int = Field(default=0, ge=0)
    supersedes: int | None = None
    note: str | None = None
    created_at: str = Field(default_factory=now_iso)

    @staticmethod
    def make_id(kind: str, subject: str, predicate: str) -> str:
        return content_id({"kind": kind, "subject": subject, "predicate": predicate}, 24)

    @property
    def node(self) -> str:
        return f"statement:{self.id}@{self.version}"

    def same_content(self, other: Statement) -> bool:
        keys = {"value", "status", "confidence", "interval", "derived_by", "evidence_count"}
        return self.model_dump(include=keys) == other.model_dump(include=keys)


class SemanticMemory:
    TABLE = "statements"

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store

    def assert_statement(self, stmt: Statement, evidence: Sequence[str] = ()) -> Statement:
        """Store ``stmt`` as a new version unless the current version says the same.

        ``evidence`` lists provenance nodes (``experience:<id>``, ``statement:<id>@<v>``...).
        """
        sid = Statement.make_id(stmt.kind, stmt.subject, stmt.predicate)
        if stmt.status == "verified":
            self._check_verified_evidence(evidence)
        stmt = stmt.model_copy(update={"evidence_count": len(evidence)})
        current = self.get(sid)
        if current is not None and current.same_content(stmt):
            return current
        version = 1 if current is None else current.version + 1
        new = stmt.model_copy(
            update={
                "id": sid,
                "version": version,
                "supersedes": None if current is None else current.version,
                "evidence_count": len(evidence),
                "created_at": now_iso(),
            }
        )
        edges = [(new.node, "derived_from", e) for e in evidence]
        if current is not None:
            edges.append((new.node, "supersedes", current.node))
        with self.store.transaction():
            self.store.insert_version(
                self.TABLE,
                sid,
                version,
                new.status,
                f"{new.subject} {new.predicate}",
                new.model_dump_json(),
            )
            self.store.add_edges(edges)
        return new

    def deprecate(self, stmt_id: str, reason: str) -> Statement:
        current = self.get(stmt_id)
        if current is None:
            raise KeyError(stmt_id)
        if current.status == "deprecated":
            return current
        evidence = [
            dst for _, rel, dst in self.store.edges_from(current.node) if rel == "derived_from"
        ]
        stmt = current.model_copy(update={"status": "deprecated", "note": reason})
        return self.assert_statement(stmt, evidence)

    def get(self, stmt_id: str, version: int | None = None) -> Statement | None:
        raw = self.store.get_version(self.TABLE, stmt_id, version)
        return None if raw is None else Statement.model_validate_json(raw)

    def history(self, stmt_id: str) -> list[Statement]:
        return [Statement.model_validate_json(r) for r in self.store.history(self.TABLE, stmt_id)]

    def current(self, status: StatementStatus | None = None) -> list[Statement]:
        return [Statement.model_validate_json(r) for r in self.store.current(self.TABLE, status)]

    def find(self, subject: str | None = None, predicate: str | None = None) -> list[Statement]:
        return [
            s
            for s in self.current()
            if (subject is None or s.subject == subject)
            and (predicate is None or s.predicate == predicate)
        ]

    def _check_verified_evidence(self, evidence: Sequence[str]) -> None:
        if not evidence:
            raise ValueError("a verified statement needs evidence")
        exp_ids = [e.removeprefix("experience:") for e in evidence if e.startswith("experience:")]
        if len(exp_ids) != len(evidence):
            raise ValueError("verified statements may only cite experiences as evidence")
        found: dict[str, str] = {}
        for i in range(0, len(exp_ids), 500):
            chunk = exp_ids[i : i + 500]
            rows = self.store.execute(
                f"SELECT id, verification FROM experiences WHERE id IN "
                f"({','.join('?' * len(chunk))})",
                chunk,
            ).fetchall()
            found.update({str(a): str(b) for a, b in rows})
        missing = [e for e in exp_ids if e not in found]
        if missing:
            raise ValueError(f"evidence not in episodic memory: {missing[:3]}...")
        unverified = [e for e in exp_ids if found[e] != "verified"]
        if unverified:
            raise ValueError(f"evidence not verified: {unverified[:3]}...")


def derive_performance(
    experiences: Iterable[Experience],
) -> list[tuple[Statement, list[str]]]:
    """Exact-match statements per (model, task, split) from verified attempts."""
    groups: dict[tuple[str, str, str], list[Experience]] = defaultdict(list)
    for exp in experiences:
        if exp.is_verified and exp.verification.passed is not None:
            groups[(exp.model.node, exp.task_id, exp.split)].append(exp)
    out = []
    for (model_node, task_id, split), exps in sorted(groups.items()):
        n = len(exps)
        k = sum(1 for e in exps if e.verification.passed)
        stmt = Statement(
            kind="performance",
            subject=model_node,
            predicate=f"exact_match[{task_id}|{split}]",
            value={"k": k, "n": n, "rate": k / n},
            status="verified",
            interval=wilson_interval(k, n),
            derived_by=PERFORMANCE_RULE,
            note="exact match of greedy predictions, verified by the task's reference solver",
        )
        out.append((stmt, [e.node for e in exps]))
    return out
