"""One handle on the logically separate knowledge stores of a single database."""

from __future__ import annotations

from pathlib import Path

from synapse.knowledge.episodic import EpisodicMemory
from synapse.knowledge.provenance import Trace, trace
from synapse.knowledge.semantic import SemanticMemory
from synapse.knowledge.skills import SkillLibrary
from synapse.knowledge.store import KnowledgeStore


class KnowledgeBase:
    def __init__(self, path: Path | str) -> None:
        self.store = KnowledgeStore(path)
        self.episodic = EpisodicMemory(self.store)
        self.semantic = SemanticMemory(self.store)
        self.skills = SkillLibrary(self.store)

    def trace(self, node: str, max_depth: int = 16) -> Trace:
        return trace(self.store, node, max_depth)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> KnowledgeBase:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
