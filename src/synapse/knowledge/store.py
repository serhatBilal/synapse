"""Append-only SQLite storage shared by the knowledge stores.

One database file holds logically separate tables:

=================  ==============================================================
``experiences``    episodic memory: one immutable row per experience
``statements``     semantic memory: versioned statements, key ``(id, version)``
``skills``         skill library: versioned skills, key ``(id, version)``
``skill_events``   lifecycle transitions with reason and evidence
``edges``          provenance graph: ``src --relation--> dst``
``decisions``      learning-controller decisions (Phase 4), in order
=================  ==============================================================

Triggers reject every ``UPDATE`` and ``DELETE``: revisions, status changes and deprecations
are new versions, so the history of how knowledge was acquired is never lost. A new version
must be exactly ``latest + 1``.

``content_digest()`` hashes the logical content without timestamps, so two stores built by
reproduced runs can be compared for equality.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from synapse.experience.records import canonical_json, now_iso

STORE_SCHEMA_VERSION = "knowledge-store/v1"
VERSIONED_TABLES = ("statements", "skills")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS experiences (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    family TEXT NOT NULL,
    split TEXT NOT NULL,
    verification TEXT NOT NULL,
    outcome TEXT NOT NULL,
    model_node TEXT NOT NULL,
    run_id TEXT,
    created_at TEXT NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_exp_task ON experiences (task_id, split);
CREATE TABLE IF NOT EXISTS statements (
    id TEXT NOT NULL, version INTEGER NOT NULL, status TEXT NOT NULL, label TEXT NOT NULL,
    created_at TEXT NOT NULL, record TEXT NOT NULL, PRIMARY KEY (id, version)
);
CREATE TABLE IF NOT EXISTS skills (
    id TEXT NOT NULL, version INTEGER NOT NULL, status TEXT NOT NULL, label TEXT NOT NULL,
    created_at TEXT NOT NULL, record TEXT NOT NULL, PRIMARY KEY (id, version)
);
CREATE TABLE IF NOT EXISTS skill_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    skill_id TEXT NOT NULL,
    from_version INTEGER,
    to_version INTEGER NOT NULL,
    action TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    reason TEXT NOT NULL,
    evidence TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    src TEXT NOT NULL, relation TEXT NOT NULL, dst TEXT NOT NULL,
    PRIMARY KEY (src, relation, dst)
);
CREATE INDEX IF NOT EXISTS ix_edges_dst ON edges (dst);
CREATE TABLE IF NOT EXISTS decisions (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    id TEXT UNIQUE NOT NULL,
    type TEXT NOT NULL,
    subject TEXT NOT NULL,
    rule TEXT NOT NULL,
    created_at TEXT NOT NULL,
    record TEXT NOT NULL
);
"""
_APPEND_ONLY_TABLES = (
    "meta",
    "experiences",
    *VERSIONED_TABLES,
    "skill_events",
    "edges",
    "decisions",
)


class AppendOnlyError(RuntimeError):
    pass


class VersionConflictError(RuntimeError):
    pass


class KnowledgeStore:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, isolation_level=None)  # explicit transactions
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(_SCHEMA)
        for table in _APPEND_ONLY_TABLES:
            for op in ("UPDATE", "DELETE"):
                self.conn.execute(
                    f"CREATE TRIGGER IF NOT EXISTS no_{op.lower()}_{table} BEFORE {op} ON {table} "
                    f"BEGIN SELECT RAISE(ABORT, 'append-only: {op} on {table}'); END"
                )
        row = self.conn.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
        if row is None:
            self.conn.execute(
                "INSERT INTO meta VALUES ('schema', ?), ('created_at', ?)",
                (STORE_SCHEMA_VERSION, now_iso()),
            )
        elif row[0] != STORE_SCHEMA_VERSION:
            raise RuntimeError(f"{self.path}: schema {row[0]!r}, expected {STORE_SCHEMA_VERSION}")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> KnowledgeStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    def execute(self, sql: str, args: Iterable[Any] = ()) -> sqlite3.Cursor:
        try:
            return self.conn.execute(sql, tuple(args))
        except sqlite3.IntegrityError as err:
            if "append-only" in str(err):
                raise AppendOnlyError(str(err)) from err
            raise

    # ------------------------------------------------------------------ versioned rows
    def latest_version(self, table: str, item_id: str) -> int | None:
        self._check_table(table)
        row = self.execute(f"SELECT MAX(version) FROM {table} WHERE id=?", (item_id,)).fetchone()
        return None if row[0] is None else int(row[0])

    def insert_version(
        self, table: str, item_id: str, version: int, status: str, label: str, record: str
    ) -> None:
        """Insert ``(item_id, version)``; ``version`` must be latest + 1 (or 1 for a new id).

        Call inside ``transaction()`` together with the edges/events that belong to it.
        """
        latest = self.latest_version(table, item_id)
        expected = 1 if latest is None else latest + 1
        if version != expected:
            raise VersionConflictError(f"{table}/{item_id}: version {version}, expected {expected}")
        self.execute(
            f"INSERT INTO {table} (id, version, status, label, created_at, record) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (item_id, version, status, label, now_iso(), record),
        )

    def get_version(self, table: str, item_id: str, version: int | None = None) -> str | None:
        self._check_table(table)
        if version is None:
            version = self.latest_version(table, item_id)
            if version is None:
                return None
        row = self.execute(
            f"SELECT record FROM {table} WHERE id=? AND version=?", (item_id, version)
        ).fetchone()
        return None if row is None else str(row[0])

    def history(self, table: str, item_id: str) -> list[str]:
        self._check_table(table)
        rows = self.execute(
            f"SELECT record FROM {table} WHERE id=? ORDER BY version", (item_id,)
        ).fetchall()
        return [str(r[0]) for r in rows]

    def current(self, table: str, status: str | None = None) -> list[str]:
        """Latest version of every item (optionally only those with ``status``)."""
        self._check_table(table)
        sql = (
            f"SELECT t.record FROM {table} t JOIN (SELECT id, MAX(version) v FROM {table} "
            "GROUP BY id) m ON t.id = m.id AND t.version = m.v"
        )
        args: tuple[Any, ...] = ()
        if status is not None:
            sql += " WHERE t.status = ?"
            args = (status,)
        return [str(r[0]) for r in self.execute(sql + " ORDER BY t.id", args).fetchall()]

    @staticmethod
    def _check_table(table: str) -> None:
        if table not in VERSIONED_TABLES:
            raise ValueError(f"not a versioned table: {table!r}")

    # ------------------------------------------------------------------ provenance edges
    def add_edges(self, edges: Iterable[tuple[str, str, str]]) -> None:
        self.conn.executemany(
            "INSERT OR IGNORE INTO edges (src, relation, dst) VALUES (?,?,?)", list(edges)
        )

    def edges_from(self, node: str) -> list[tuple[str, str, str]]:
        rows = self.execute(
            "SELECT src, relation, dst FROM edges WHERE src=? ORDER BY relation, dst", (node,)
        ).fetchall()
        return [(str(a), str(b), str(c)) for a, b, c in rows]

    def edges_to(self, node: str) -> list[tuple[str, str, str]]:
        rows = self.execute(
            "SELECT src, relation, dst FROM edges WHERE dst=? ORDER BY relation, src", (node,)
        ).fetchall()
        return [(str(a), str(b), str(c)) for a, b, c in rows]

    # ------------------------------------------------------------------ reproducibility
    def content_digest(self) -> str:
        """SHA-256 of the logical content, excluding timestamps and wall-clock costs."""
        h = hashlib.sha256(STORE_SCHEMA_VERSION.encode())
        for (eid,) in self.execute("SELECT id FROM experiences ORDER BY id"):
            h.update(f"E{eid};".encode())
        for table in VERSIONED_TABLES:
            for item_id, version, record in self.execute(
                f"SELECT id, version, record FROM {table} ORDER BY id, version"
            ):
                h.update(f"{table}|{item_id}|{version}|{_strip_time(record)};".encode())
        for row in self.execute(
            "SELECT skill_id, from_version, to_version, action, from_status, to_status, reason, "
            "evidence FROM skill_events ORDER BY skill_id, to_version, seq"
        ):
            h.update(f"ev|{row};".encode())
        for row in self.execute("SELECT src, relation, dst FROM edges ORDER BY src, relation, dst"):
            h.update(f"edge|{row};".encode())
        # Decisions were added in Phase 4 without a schema bump (the table is additive); stores
        # without decisions keep the digest they had before.
        for (record,) in self.execute("SELECT record FROM decisions ORDER BY seq"):
            h.update(f"decision|{_strip_time(record)};".encode())
        return h.hexdigest()

    def counts(self) -> dict[str, int]:
        out = {}
        for table in ("experiences", *VERSIONED_TABLES, "skill_events", "edges"):
            out[table] = int(self.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        n_decisions = int(self.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])
        if n_decisions:
            out["decisions"] = n_decisions
        return out


def _strip_time(record: str) -> str:
    data = json.loads(record)
    data.pop("created_at", None)
    data.pop("timing", None)  # wall-clock measurements (decisions)
    return canonical_json(data)
