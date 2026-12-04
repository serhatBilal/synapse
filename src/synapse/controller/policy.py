"""Transparent, configurable decision rules of the learning controller (spec section 4.3).

Every threshold the controller uses is a field here; the policy's version and digest are
recorded with every decision, so a decision can always be traced to the exact rules that made
it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from synapse.core.config import StrictModel
from synapse.experience.records import content_id
from synapse.knowledge.skills import SkillPolicy

POLICY_VERSION: Literal["rules/1"] = "rules/1"
Strategy = Literal["naive", "replay"]


class ControllerPolicy(StrictModel):
    version: Literal["rules/1"] = POLICY_VERSION

    # STORE / REJECT
    min_batch_reliability: float = Field(default=0.9, ge=0.0, le=1.0)

    # EXTRACT / UPDATE
    min_skill_evidence: int = Field(default=50, gt=0)
    skill: SkillPolicy = SkillPolicy()
    skill_validation_size: int = Field(default=200, gt=0)

    # ADAPT
    target_accuracy: float = Field(default=0.95, gt=0.0, le=1.0)  # no update above this (val)
    min_train_evidence: int = Field(default=500, gt=0)
    min_expected_value: float = Field(default=0.1, ge=0.0, le=1.0)
    adapt_when_skill_available: bool = True
    strategies: tuple[Strategy, ...] = ("naive", "replay")  # tried in order
    skip_harmful_strategies: bool = True  # drop a strategy once it harmed protected tasks
    steps_per_attempt: int = Field(default=1500, gt=0)
    max_steps_per_event: int = Field(default=3000, gt=0)  # cost budget over all attempts
    replay_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)

    # review: CONSOLIDATE / ROLLBACK
    min_gain: float = Field(default=0.2, gt=0.0, le=1.0)  # val exact match on the target task
    protected_tolerance: float = Field(default=0.05, ge=0.0, le=1.0)  # max val drop allowed

    @model_validator(mode="after")
    def _check(self) -> ControllerPolicy:
        if not self.strategies:
            raise ValueError("at least one adaptation strategy is needed")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("duplicate strategies")
        if self.steps_per_attempt > self.max_steps_per_event:
            raise ValueError("steps_per_attempt exceeds max_steps_per_event")
        return self

    @property
    def label(self) -> str:
        return f"{self.version}#{content_id(self.model_dump(mode='json'), 12)}"
