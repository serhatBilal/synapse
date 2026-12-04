import random
from pathlib import Path

import pytest

from phase2_helpers import NEURAL, SPEC, examples, make_exp
from synapse.evaluation.metrics import wilson_interval
from synapse.evaluation.skill_eval import evaluate_skill
from synapse.experience.validation import ExperienceValidator
from synapse.knowledge.base import KnowledgeBase
from synapse.knowledge.induction import LeakageError, induce_string_skill
from synapse.knowledge.programs import PRIMITIVES, StringProgram
from synapse.knowledge.semantic import Statement, derive_performance
from synapse.knowledge.skills import LifecycleError, SkillPolicy
from synapse.knowledge.store import AppendOnlyError, VersionConflictError
from synapse.tasks.data import make_eval_set
from synapse.tasks.families import ComposeTask, TransformTask, apply_string_op

COMPOSE = ComposeTask(outer="rotate1", inner="reverse", max_len=6, length_extra=2)
VALIDATOR = ExperienceValidator([SPEC, COMPOSE])


def _kb(tmp_path: Path) -> KnowledgeBase:
    return KnowledgeBase(tmp_path / "kb.db")


def _verified(split: str = "train", n: int = 40, spec=SPEC, correct: bool = True):  # type: ignore[no-untyped-def]
    out = []
    for ex in examples(split, n, spec):
        pred = ex.target if correct else ex.target[::-1]
        out.append(VALIDATOR.validate(make_exp(ex, split, spec, prediction=pred)))
    return out


# ---------------------------------------------------------------- store
def test_store_is_append_only(tmp_path: Path) -> None:
    with _kb(tmp_path) as kb:
        kb.episodic.add(_verified(n=3))
        for sql in ("UPDATE experiences SET split='val'", "DELETE FROM experiences"):
            with pytest.raises(AppendOnlyError):
                kb.store.execute(sql)
        assert kb.episodic.count() == 3


def test_versions_must_be_consecutive(tmp_path: Path) -> None:
    with _kb(tmp_path) as kb, pytest.raises(VersionConflictError):
        kb.store.insert_version("statements", "x", 2, "hypothesis", "l", "{}")


# ---------------------------------------------------------------- episodic
def test_episodic_add_is_idempotent_and_queryable(tmp_path: Path) -> None:
    recs = _verified(n=10) + _verified(n=5, correct=False, split="val")
    with _kb(tmp_path) as kb:
        assert kb.episodic.add(recs) == 15
        assert kb.episodic.add(recs) == 0
        assert len(kb.episodic.query(split="val", outcome="failure")) == 5
        assert kb.episodic.get(recs[0].id) == recs[0]
        assert (recs[0].node, "produced_by", NEURAL.node) in kb.store.edges_from(recs[0].node)
        with pytest.raises(ValueError, match="validate it first"):
            kb.episodic.add([recs[0].model_copy(update={"id": "forged"})])


# ---------------------------------------------------------------- semantic
def test_verified_statements_need_verified_evidence(tmp_path: Path) -> None:
    stmt = Statement(
        kind="fact", subject="s", predicate="p", value=1, status="verified", derived_by="test"
    )
    good = _verified(n=2)
    rejected = VALIDATOR.validate(make_exp(examples("val")[0], "train"))
    assert rejected.verification.status == "rejected"
    with _kb(tmp_path) as kb:
        kb.episodic.add([*good, rejected])
        with pytest.raises(ValueError, match="needs evidence"):
            kb.semantic.assert_statement(stmt)
        with pytest.raises(ValueError, match="not verified"):
            kb.semantic.assert_statement(stmt, [rejected.node])
        with pytest.raises(ValueError, match="not in episodic"):
            kb.semantic.assert_statement(stmt, ["experience:missing"])
        hypothesis = stmt.model_copy(update={"status": "hypothesis"})
        assert kb.semantic.assert_statement(hypothesis).version == 1  # allowed without evidence
        v2 = kb.semantic.assert_statement(stmt, [g.node for g in good])
        assert (v2.version, v2.supersedes, v2.evidence_count) == (2, 1, 2)


def test_statement_versioning_and_deprecation(tmp_path: Path) -> None:
    recs = _verified(n=20) + _verified(n=10, split="val", correct=False)
    with _kb(tmp_path) as kb:
        kb.episodic.add(recs)
        stmts = derive_performance(recs)
        assert {s.predicate: s.value["k"] for s, _ in stmts} == {
            "exact_match[transform/reverse|train]": 20,
            "exact_match[transform/reverse|val]": 0,
        }
        first = [kb.semantic.assert_statement(s, ev) for s, ev in stmts]
        again = [kb.semantic.assert_statement(s, ev) for s, ev in stmts]
        assert [s.version for s in again] == [1, 1]  # unchanged content: no new version
        dep = kb.semantic.deprecate(first[0].id, "model superseded")
        assert dep.version == 2 and dep.status == "deprecated"
        assert [s.status for s in kb.semantic.history(first[0].id)] == ["verified", "deprecated"]
        assert len(kb.semantic.current("verified")) == 1


def test_wilson_interval() -> None:
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-4)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


# ---------------------------------------------------------------- programs / induction
def test_primitives_agree_with_independent_generator_ops() -> None:
    rng = random.Random(0)
    shared = set(PRIMITIVES) & {"reverse", "rotate1", "rotate2", "caesar3", "sort", "swap_pairs"}
    assert len(shared) == 6
    for _ in range(200):
        xs = [rng.randrange(16) for _ in range(rng.randrange(1, 12))]
        for op in shared:
            assert PRIMITIVES[op](xs, 16) == apply_string_op(op, xs, 16), (op, xs)


def test_induction_finds_programs_and_refuses_leakage() -> None:
    res = induce_string_skill(_verified(n=60))
    assert res.consistent == [("reverse",)]
    assert res.candidates[0].procedure.steps == ("reverse",)
    comp = induce_string_skill(_verified(n=60, spec=COMPOSE))
    assert ("reverse", "rotate1") in comp.consistent  # inner first, then outer
    assert all(len(s) == 2 for s in comp.consistent)
    with pytest.raises(LeakageError):
        induce_string_skill(_verified(n=5, split="val"))


def test_successful_attempts_source_uses_only_passed() -> None:
    mixed = _verified(n=30) + _verified(n=30, correct=False)
    res = induce_string_skill(mixed, source="successful_attempts")
    assert res.n_pairs == 30 and len(res.evidence) == 30
    none_ok = induce_string_skill(_verified(n=30, correct=False), source="successful_attempts")
    assert none_ok.candidates == []  # fewer than min_pairs


# ---------------------------------------------------------------- skills
def test_skill_lifecycle(tmp_path: Path) -> None:
    res = induce_string_skill(_verified(n=60))
    val = make_eval_set(SPEC, "val", 120, seed=1)
    policy = SkillPolicy(min_examples=100, min_accuracy=1.0)
    with _kb(tmp_path) as kb:
        kb.episodic.add(_verified(n=60))
        skill = kb.skills.propose(res.candidates[0], res.evidence)
        with pytest.raises(LifecycleError):
            kb.skills.approve(skill.id, "skipping validation is not allowed")
        with pytest.raises(LifecycleError, match="already exists"):
            kb.skills.propose(res.candidates[0], res.evidence)
        record = evaluate_skill(skill, val, "val")
        assert record.accuracy == 1.0
        skill = kb.skills.validate(skill.id, record, policy)
        skill = kb.skills.approve(skill.id, "ok")
        assert skill.status == "approved" and skill.last_verification == "passed"
        assert kb.skills.for_task("transform/reverse")[0].id == skill.id

        # A wrong procedure fails re-verification -> deprecated; then revise -> new candidate.
        other = TransformTask(op="sort", max_len=6, length_extra=2)
        bad_record = evaluate_skill(skill, make_eval_set(other, "val", 120, seed=1), "val")
        assert bad_record.accuracy < 1.0 and bad_record.failures
        skill = kb.skills.reverify(skill.id, bad_record, policy)
        assert skill.status == "deprecated" and skill.last_verification == "failed"
        revised = kb.skills.revise(
            skill.id, StringProgram(steps=("reverse",), alphabet=16, n_prefix=1), "retry"
        )
        assert (revised.version, revised.status) == (5, "candidate")
        actions = [e["action"] for e in kb.skills.events(skill.id)]
        assert actions == ["propose", "validate", "approve", "reverify", "revise"]
        assert [s.status for s in kb.skills.history(skill.id)] == [
            "candidate",
            "validated",
            "approved",
            "deprecated",
            "candidate",
        ]


def test_validation_failure_rejects_candidate(tmp_path: Path) -> None:
    wrong = (
        induce_string_skill(_verified(n=60))
        .candidates[0]
        .model_copy(update={"procedure": StringProgram(steps=("sort",), alphabet=16, n_prefix=1)})
    )
    with _kb(tmp_path) as kb:
        skill = kb.skills.propose(wrong, [])
        record = evaluate_skill(skill, make_eval_set(SPEC, "val", 120, seed=1), "val")
        skill = kb.skills.validate(skill.id, record, SkillPolicy())
        assert skill.status == "rejected" and skill.known_failures


# ---------------------------------------------------------------- provenance
def test_trace_reaches_checkpoint_and_run(tmp_path: Path) -> None:
    recs = _verified(n=30)
    with _kb(tmp_path) as kb:
        kb.episodic.add(recs)
        stmt, ev = derive_performance(recs)[0]
        stored = kb.semantic.assert_statement(stmt, ev)
        tr = kb.trace(stored.node)
        assert len(tr.of_kind("experience")) == 30
        assert tr.of_kind("checkpoint") == [NEURAL.node]
        assert tr.of_kind("run") == ["run:run1"]
        res = induce_string_skill(recs)
        skill = kb.skills.propose(res.candidates[0], res.evidence)
        assert NEURAL.node in kb.trace(skill.node).nodes


def test_same_interaction_from_two_runs_is_one_experience(tmp_path: Path) -> None:
    from phase2_helpers import PROV

    recs = _verified(n=5)
    rerun = [
        VALIDATOR.validate(
            make_exp(
                ex,
                "train",
                prediction=ex.target,
                provenance=PROV.model_copy(update={"run_id": "run2"}),
            )
        )
        for ex in examples("train", 5)
    ]
    assert [r.id for r in rerun] == [r.id for r in recs]
    with _kb(tmp_path) as kb:
        assert kb.episodic.add(recs) == 5
        assert kb.episodic.add(rerun) == 0
        runs = {dst for _, rel, dst in kb.store.edges_from(recs[0].node) if rel == "recorded_in"}
        assert runs == {"run:run1", "run:run2"}


def test_content_digest_ignores_timestamps(tmp_path: Path) -> None:
    digests = []
    for name in ("a", "b"):
        with KnowledgeBase(tmp_path / f"{name}.db") as kb:
            recs = _verified(n=20)
            kb.episodic.add(recs)
            for s, ev in derive_performance(recs):
                kb.semantic.assert_statement(s, ev)
            digests.append(kb.store.content_digest())
    assert digests[0] == digests[1]
