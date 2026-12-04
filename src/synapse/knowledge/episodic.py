"""Episodic memory: individual experiences with their complete provenance (spec section 6.5).

Each stored experience also gets provenance edges ``experience --produced_by--> checkpoint``
(or model) and ``experience --recorded_in--> run``. Storing is idempotent: an experience id is
a hash of the interaction, so recording the same interaction twice keeps one row (with the
first recording's provenance) and adds a ``recorded_in`` edge for each recording run.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from synapse.experience.records import Experience
from synapse.knowledge.store import KnowledgeStore


class EpisodicMemory:
    def __init__(self, store: KnowledgeStore) -> None:
        self.store = store

    def add(self, experiences: Iterable[Experience]) -> int:
        """Store experiences; returns how many were new. Ids must match content."""
        rows, edges = [], []
        for exp in experiences:
            if not exp.id or exp.id != exp.compute_id():
                raise ValueError("experience id missing or inconsistent; validate it first")
            rows.append(
                (
                    exp.id,
                    exp.task_id,
                    exp.family,
                    exp.split,
                    exp.verification.status,
                    exp.outcome,
                    exp.model.node,
                    exp.provenance.run_id,
                    exp.created_at,
                    exp.model_dump_json(),
                )
            )
            edges.append((exp.node, "produced_by", exp.model.node))
            if exp.provenance.run_id:
                edges.append((exp.node, "recorded_in", f"run:{exp.provenance.run_id}"))
        with self.store.transaction() as conn:
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO experiences (id, task_id, family, split, verification, "
                "outcome, model_node, run_id, created_at, record) VALUES (?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
            new = conn.total_changes - before
            self.store.add_edges(edges)
        return new

    def get(self, exp_id: str) -> Experience | None:
        row = self.store.execute("SELECT record FROM experiences WHERE id=?", (exp_id,)).fetchone()
        return None if row is None else Experience.model_validate_json(row[0])

    def query(
        self,
        *,
        task_id: str | None = None,
        split: str | None = None,
        verification: str | None = None,
        outcome: str | None = None,
        model_node: str | None = None,
    ) -> list[Experience]:
        """Experiences matching all given filters, ordered by id (deterministic)."""
        clauses, args = [], []
        filters: dict[str, Any] = {
            "task_id": task_id,
            "split": split,
            "verification": verification,
            "outcome": outcome,
            "model_node": model_node,
        }
        for column, value in filters.items():
            if value is not None:
                clauses.append(f"{column} = ?")
                args.append(value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.store.execute(
            f"SELECT record FROM experiences{where} ORDER BY id", args
        ).fetchall()
        return [Experience.model_validate_json(r[0]) for r in rows]

    def task_ids(self) -> list[str]:
        rows = self.store.execute("SELECT DISTINCT task_id FROM experiences ORDER BY task_id")
        return [str(r[0]) for r in rows.fetchall()]

    def count(self) -> int:
        return int(self.store.execute("SELECT COUNT(*) FROM experiences").fetchone()[0])
