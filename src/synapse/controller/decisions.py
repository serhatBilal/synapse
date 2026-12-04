"""Learning decisions and their append-only log (spec sections 4.3, 6.7).

Every decision records its type, the subject it is about, the rule that produced it, a
plain-language explanation, the assessment (the eight criteria of spec section 6.7) where one
was made, the measurements it used and the evidence it cites. Decisions are immutable rows of
the ``decisions`` table; each one names the previous decision of the run (``parent``), so the
log is a hash chain: a decision id covers its content and its parent's id.

Evidence is stored as provenance edges (``decision --cites--> node``); STORE and REJECT
decisions additionally ``admit`` or ``reject`` individual experiences. Learning reads only
experiences that some STORE decision admitted (``DecisionLog.admitted``).

Wall-clock values go in ``timing``, which is excluded from the id and from the store digest,
so a reproduced run produces the same decision ids.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from typing import Any, Literal

from pydantic import Field

from synapse.core.config import StrictModel
from synapse.experience.records import content_id, now_iso
from synapse.knowledge.store import KnowledgeStore

DecisionType = Literal["STORE", "REJECT", "EXTRACT", "UPDATE", "ADAPT", "CONSOLIDATE", "ROLLBACK"]
DECISION_TYPES: tuple[DecisionType, ...] = (
    "STORE",
    "REJECT",
    "EXTRACT",
    "UPDATE",
    "ADAPT",
    "CONSOLIDATE",
    "ROLLBACK",
)


class Criterion(StrictModel):
    """One criterion of an assessment: a value and how it was obtained."""

    value: float | None
    basis: str


class Assessment(StrictModel):
    """The eight criteria of spec section 6.7 for one candidate learning event."""

    novelty: Criterion
    reliability: Criterion
    repeatability: Criterion
    generalization: Criterion
    transfer: Criterion
    interference_risk: Criterion
    cost: Criterion
    expected_value: Criterion


class Measurement(StrictModel):
    """Exact match of one model state on one frozen example set (validation data only)."""

    task_id: str
    split: str
    k: int = Field(ge=0)
    n: int = Field(gt=0)
    dataset_version: str
    model_node: str

    @property
    def rate(self) -> float:
        return self.k / self.n


class Decision(StrictModel):
    id: str = ""
    seq: int = 0  # position in the run's log, from 1
    type: DecisionType
    subject: str  # e.g. "task:transform/reverse", "skill:<id>@<v>", "checkpoint:..."
    rule: str  # which rule fired, e.g. "adapt/below-target"
    explanation: str
    policy: str  # policy version and digest
    assessment: Assessment | None = None
    measurements: dict[str, Any] = Field(default_factory=dict)
    evidence_count: int = Field(default=0, ge=0)
    evidence_digest: str | None = None  # SHA-256 over the sorted evidence nodes
    refers_to: tuple[str, ...] = ()  # earlier decisions this one acts on (e.g. a review)
    parent: str | None = None  # previous decision in the log
    timing: dict[str, float] = Field(default_factory=dict)
    created_at: str = Field(default_factory=now_iso)

    @property
    def node(self) -> str:
        return f"decision:{self.id}"

    def identity(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude={"id", "timing", "created_at"})

    def compute_id(self) -> str:
        return content_id(self.identity())


def evidence_digest(nodes: Iterable[str]) -> str:
    h = hashlib.sha256()
    for n in sorted(set(nodes)):
        h.update(f"{n};".encode())
    return h.hexdigest()


class DecisionLog:
    """Append-only decision log inside a knowledge store."""

    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store

    def last(self) -> Decision | None:
        row = self.store.execute(
            "SELECT record FROM decisions ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        return None if row is None else Decision.model_validate_json(row[0])

    def record(
        self,
        decision: Decision,
        evidence: Sequence[str] = (),
        *,
        admits: Sequence[str] = (),
        rejects: Sequence[str] = (),
        extra_edges: Sequence[tuple[str, str]] = (),
    ) -> Decision:
        """Write ``decision`` with its edges in one transaction and return the stored copy.

        ``evidence``: nodes the decision is based on. ``admits``/``rejects``: experience nodes
        the decision makes eligible / ineligible for learning. ``extra_edges``: further
        ``(relation, dst)`` edges from the decision node.
        """
        with self.store.transaction():
            prev = self.last()
            new = decision.model_copy(
                update={
                    "seq": 1 if prev is None else prev.seq + 1,
                    "parent": None if prev is None else prev.id,
                    "evidence_count": len(set(evidence)),
                    "evidence_digest": evidence_digest(evidence) if evidence else None,
                    "created_at": now_iso(),
                }
            )
            new = new.model_copy(update={"id": new.compute_id()})
            self.store.execute(
                "INSERT INTO decisions (id, type, subject, rule, created_at, record) "
                "VALUES (?,?,?,?,?,?)",
                (new.id, new.type, new.subject, new.rule, new.created_at, new.model_dump_json()),
            )
            edges = [(new.node, "about", new.subject)]
            edges += [(new.node, "cites", e) for e in evidence]
            edges += [(new.node, "admits", e) for e in admits]
            edges += [(new.node, "rejects", e) for e in rejects]
            edges += [(new.node, "acts_on", f"decision:{d}") for d in new.refers_to]
            if new.parent is not None:
                edges.append((new.node, "follows", f"decision:{new.parent}"))
            edges += [(new.node, rel, dst) for rel, dst in extra_edges]
            self.store.add_edges(edges)
        return new

    # ------------------------------------------------------------------ queries
    def all(self, type: DecisionType | None = None) -> list[Decision]:
        sql, args = "SELECT record FROM decisions", []
        if type is not None:
            sql, args = sql + " WHERE type=?", [type]
        rows = self.store.execute(sql + " ORDER BY seq", args).fetchall()
        return [Decision.model_validate_json(r[0]) for r in rows]

    def get(self, decision_id: str) -> Decision | None:
        row = self.store.execute(
            "SELECT record FROM decisions WHERE id=?", (decision_id,)
        ).fetchone()
        return None if row is None else Decision.model_validate_json(row[0])

    def counts(self) -> dict[str, int]:
        rows = self.store.execute("SELECT type, COUNT(*) FROM decisions GROUP BY type").fetchall()
        found = {str(t): int(c) for t, c in rows}
        return {t: found.get(t, 0) for t in DECISION_TYPES}

    def admitted(self, nodes: Sequence[str] | None = None) -> set[str]:
        """Experience nodes admitted by a STORE decision (optionally restricted to ``nodes``)."""
        rows = self.store.execute(
            "SELECT DISTINCT dst FROM edges WHERE relation='admits'"
        ).fetchall()
        found = {str(r[0]) for r in rows}
        return found if nodes is None else found & set(nodes)

    def verify_chain(self) -> None:
        """Recompute every id and parent link; raises ``ValueError`` on any mismatch."""
        prev: Decision | None = None
        for d in self.all():
            if d.compute_id() != d.id:
                raise ValueError(f"decision {d.seq}: id does not match content")
            if d.parent != (None if prev is None else prev.id):
                raise ValueError(f"decision {d.seq}: broken parent link")
            prev = d

    def to_json(self) -> list[dict[str, Any]]:
        return [json.loads(d.model_dump_json()) for d in self.all()]
