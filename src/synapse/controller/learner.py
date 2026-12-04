"""What the controller needs from a learning system (the internal learning side, spec 4.2).

The controller never touches parameters. It works through this protocol, so the same rules
drive the Neural Research Engine (``neural_learner.NeuralLearner``) and, later, other engines.
A learner must be able to persist its current state, restore a persisted state bit-identically
(rollback), measure exact match on given examples, produce attempts that become experiences,
and run one bounded adaptation according to an ``AdaptPlan``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import Field

from synapse.controller.policy import Strategy
from synapse.core.config import StrictModel
from synapse.experience.records import ModelRef
from synapse.tasks.data import Example


class AdaptPlan(StrictModel):
    task_id: str
    strategy: Strategy
    steps: int = Field(gt=0)
    attempt: int = Field(ge=1)
    replay_fraction: float = Field(gt=0.0, lt=1.0)
    rehearsal_tasks: tuple[str, ...] = ()  # protected tasks whose stored experience is replayed
    train_examples: int = Field(default=0, ge=0)
    rehearsal_examples: int = Field(default=0, ge=0)


@dataclass
class Attempt:
    prediction: tuple[int, ...]
    confidence: float | None


class Learner(Protocol):
    def ref(self) -> ModelRef:
        """Identity of the current parameters (must name a persisted state)."""
        ...

    def snapshot(self, label: str) -> ModelRef:
        """Persist the current parameters and return their identity."""
        ...

    def restore(self, ref: ModelRef) -> ModelRef:
        """Load a persisted state (integrity-checked) and return the identity now loaded."""
        ...

    def measure(self, examples: Sequence[Example]) -> int:
        """Number of exactly-correct outputs on ``examples``."""
        ...

    def attempt(self, examples: Sequence[Example]) -> list[Attempt]:
        """Greedy outputs on ``examples`` (become experiences after validation)."""
        ...

    def adapt(
        self, plan: AdaptPlan, train: Sequence[Example], rehearsal: Sequence[Example], seed: int
    ) -> dict[str, Any]:
        """Run the plan; returns a report (steps, loss, wall time, weight change...)."""
        ...
