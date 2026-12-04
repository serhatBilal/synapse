"""Experience records (synapse.md section 6.4).

An experience is one task interaction: what the system saw, what it produced, what actually
happened, and how that was established. Records are immutable. An experience id is the SHA-256
of the interaction itself (task, context, input, prediction, model, verification...), excluding
the timestamp, the wall-clock cost and the provenance of the recording. The same interaction
recorded twice, e.g. by a reproduced run, therefore gets the same id: episodic memory keeps the
first record, and every run that observed it is linked by a ``recorded_in`` provenance edge.

Epistemic categories the schema keeps apart:

* observed facts: ``input``, ``prediction``, ``cost`` (recorded as observed);
* model-generated hypotheses: ``claims`` with ``source="model"`` and status ``hypothesis``;
* verified outcomes: ``verification.status == "verified"`` with ``passed`` set;
* unverified claims: ``verification.status == "unverified"``;
* failed attempts: verified with ``passed == False`` (``outcome == "failure"``).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from synapse.core.config import StrictModel

SCHEMA_VERSION = "experience/v1"

ModelKind = Literal["neural", "foundation", "program", "none"]
VerificationStatus = Literal["unverified", "verified", "rejected"]
Outcome = Literal["success", "failure", "unknown"]
ClaimStatus = Literal["hypothesis", "verified", "refuted"]


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def content_id(data: Any, length: int = 32) -> str:
    return hashlib.sha256(canonical_json(data).encode()).hexdigest()[:length]


class ModelRef(StrictModel):
    """Which model produced a prediction. Holds identifiers only, never the model."""

    kind: ModelKind
    name: str
    checkpoint_id: str | None = None
    weights_digest: str | None = None
    source_run: str | None = None  # run directory the checkpoint came from
    config_hash: str | None = None
    git_commit: str | None = None

    @property
    def node(self) -> str:
        """Provenance node. Checkpoint ids such as ``step_00008000`` repeat across runs, so the
        node also carries the weights digest, which identifies the exact parameters."""
        if self.checkpoint_id and self.weights_digest:
            return f"checkpoint:{self.checkpoint_id}@{self.weights_digest[:16]}"
        if self.checkpoint_id:
            return f"checkpoint:{self.checkpoint_id}"
        return f"model:{self.name}"


class Provenance(StrictModel):
    """Where and how the record was produced."""

    run_id: str | None
    git_commit: str | None
    config_hash: str | None
    environment_digest: str | None
    seed: int | None
    dataset_version: str | None
    schema_version: str = SCHEMA_VERSION


class Claim(StrictModel):
    """A statement attached to an experience, e.g. a strategy the model says it used."""

    statement: str
    source: Literal["model", "system", "human"]
    status: ClaimStatus = "hypothesis"


class Verification(StrictModel):
    status: VerificationStatus = "unverified"
    verifier: str | None = None  # e.g. "reference_solver:transform/reverse"
    verifier_version: str | None = None
    expected: tuple[int, ...] | None = None  # the verified correct output
    passed: bool | None = None
    issues: tuple[str, ...] = ()  # why a record was rejected

    @model_validator(mode="after")
    def _consistent(self) -> Verification:
        if self.status == "verified" and (self.verifier is None or self.expected is None):
            raise ValueError("a verified record needs a verifier and the expected output")
        if self.status == "rejected" and not self.issues:
            raise ValueError("a rejected record needs at least one issue")
        return self


class Cost(StrictModel):
    wall_time_s: float = Field(ge=0.0)
    tokens: int = Field(ge=0)
    device: str


class Experience(StrictModel):
    id: str = ""
    task_id: str
    family: str
    split: str
    context: dict[str, Any] = Field(default_factory=dict)
    input: tuple[int, ...]
    prediction: tuple[int, ...] | None  # None: an observation without an attempt
    strategy: str | None = None
    actions: tuple[str, ...] = ()
    tool_interactions: tuple[dict[str, Any], ...] = ()
    claims: tuple[Claim, ...] = ()
    outcome: Outcome = "unknown"
    verification: Verification = Verification()
    feedback: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    model: ModelRef
    provenance: Provenance
    cost: Cost | None = None
    created_at: str = Field(default_factory=now_iso)

    @model_validator(mode="after")
    def _check(self) -> Experience:
        v = self.verification
        if v.status == "verified":
            expected_outcome: Outcome = (
                "unknown" if v.passed is None else ("success" if v.passed else "failure")
            )
            if self.outcome != expected_outcome:
                raise ValueError(f"outcome {self.outcome!r} contradicts verification")
        elif self.outcome != "unknown":
            raise ValueError("only a verified record can have a success/failure outcome")
        if self.prediction is None and v.passed is not None:
            raise ValueError("an observation without a prediction cannot pass or fail")
        if self.id and self.id != self.compute_id():
            raise ValueError("experience id does not match its content")
        return self

    def identity(self) -> dict[str, Any]:
        """Content that defines the interaction: everything except id, timestamp, cost and
        the provenance of this particular recording."""
        return self.model_dump(mode="json", exclude={"id", "created_at", "cost", "provenance"})

    def compute_id(self) -> str:
        return content_id(self.identity())

    def with_id(self) -> Experience:
        return self.model_copy(update={"id": self.compute_id()})

    @property
    def node(self) -> str:
        return f"experience:{self.id}"

    @property
    def is_verified(self) -> bool:
        return self.verification.status == "verified"
