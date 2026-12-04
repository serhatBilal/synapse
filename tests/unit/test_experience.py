import pytest
from pydantic import ValidationError

from phase2_helpers import PROV, SPEC, examples, make_exp
from synapse.experience.records import Experience, ModelRef
from synapse.experience.validation import ExperienceValidator


def test_correct_wrong_and_observation_records() -> None:
    v = ExperienceValidator([SPEC])
    ex = examples()[0]
    ok = v.validate(make_exp(ex, "train", prediction=ex.target))
    assert ok.is_verified and ok.verification.passed and ok.outcome == "success"
    assert ok.verification.expected == ex.target
    bad = v.validate(make_exp(ex, "train", prediction=ex.target[1:]))
    assert bad.outcome == "failure" and bad.verification.passed is False
    obs = v.validate(make_exp(ex, "train"))
    assert obs.is_verified and obs.verification.passed is None and obs.outcome == "unknown"


def test_split_mislabel_is_rejected() -> None:
    """A val prompt claimed as train must never reach skill extraction."""
    v = ExperienceValidator([SPEC])
    ex = examples("val")[0]
    rec = v.validate(make_exp(ex, "train", prediction=ex.target))
    assert rec.verification.status == "rejected"
    assert any("split mismatch" in i for i in rec.verification.issues)
    assert rec.outcome == "unknown"


def test_length_split_checks_input_length() -> None:
    v = ExperienceValidator([SPEC])
    assert v.validate(make_exp(examples("test_length")[0], "test_length")).is_verified
    short = examples("train")[0]
    rec = v.validate(make_exp(short, "test_length"))
    assert rec.verification.status == "rejected"


def test_provenance_and_model_requirements() -> None:
    v = ExperienceValidator([SPEC])
    ex = examples()[0]
    no_ckpt = make_exp(ex, "train", prediction=ex.target, model=ModelRef(kind="neural", name="m"))
    assert "checkpoint" in v.validate(no_ckpt).verification.issues[0]
    no_run = make_exp(ex, "train", provenance=PROV.model_copy(update={"run_id": None}))
    assert v.validate(no_run).verification.status == "rejected"
    unknown_task = make_exp(ex, "train", task_id="transform/nope")
    assert v.validate(unknown_task).verification.status == "rejected"


def test_ids_are_content_hashes() -> None:
    v = ExperienceValidator([SPEC])
    ex = examples()[0]
    a = v.validate(make_exp(ex, "train", prediction=ex.target, created_at="2020-01-01"))
    b = v.validate(make_exp(ex, "train", prediction=ex.target, created_at="2030-01-01"))
    assert a.id == b.id  # timestamps are not part of the identity
    c = v.validate(make_exp(ex, "train", prediction=ex.target[1:]))
    assert c.id != a.id
    with pytest.raises(ValidationError, match="id does not match"):
        Experience(**{**a.model_dump(), "feedback": "tampered"})


def test_schema_rejects_inconsistent_outcomes() -> None:
    ex = examples()[0]
    with pytest.raises(ValidationError, match="only a verified record"):
        make_exp(ex, "train", prediction=ex.target, outcome="success")
