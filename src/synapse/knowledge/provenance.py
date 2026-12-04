"""Provenance graph queries.

Nodes are strings ``<kind>:<id>``: ``experience:``, ``statement:<id>@<v>``, ``skill:<id>@<v>``,
``checkpoint:``, ``model:``, ``run:``, ``dataset:``. Edges point from what was derived to what
it was derived from (``statement --derived_from--> experience --produced_by--> checkpoint``).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from synapse.knowledge.store import KnowledgeStore


@dataclass
class Trace:
    root: str
    nodes: set[str] = field(default_factory=set)
    edges: list[tuple[str, str, str]] = field(default_factory=list)

    def of_kind(self, kind: str) -> list[str]:
        return sorted(n for n in self.nodes if n.startswith(f"{kind}:"))


def trace(store: KnowledgeStore, node: str, max_depth: int = 16) -> Trace:
    """Everything ``node`` was (transitively) derived from, breadth first."""
    out = Trace(node, {node})
    queue: deque[tuple[str, int]] = deque([(node, 0)])
    while queue:
        current, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for edge in store.edges_from(current):
            out.edges.append(edge)
            if edge[2] not in out.nodes:
                out.nodes.add(edge[2])
                queue.append((edge[2], depth + 1))
    return out


def dependents(store: KnowledgeStore, node: str) -> list[str]:
    """Nodes derived directly from ``node`` (e.g. what to re-check if a checkpoint is bad)."""
    return sorted({src for src, _, _ in store.edges_to(node)})
