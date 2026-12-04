from pathlib import Path

import pytest
import torch

from phase2_helpers import SPEC, examples, make_exp
from synapse.controller.controller import LearningController
from synapse.controller.decisions import Decision, Measurement
from synapse.controller.learner import AdaptPlan
from synapse.controller.neural_learner import NeuralLearner
from synapse.controller.policy import ControllerPolicy
from synapse.core.checkpoint import CheckpointManager, weights_digest
from synapse.experience.records import Experience, ModelRef
from synapse.experience.validation import ExperienceValidator
from synapse.knowledge.base import KnowledgeBase
from synapse.knowledge.induction import LeakageError
from synapse.knowledge.programs import StringProgram
from synapse.knowledge.skills import Skill, SkillPolicy, SkillProvenance, ValidationRecord
from synapse.knowledge.store import AppendOnlyError
from synapse.neural.models import TransformerConfig, build_model
from synapse.neural.training import OptimConfig, ScheduleConfig
from synapse.tasks.families import SequenceTask, TaskSpec, TransformTask
from synapse.tasks.vocab import VOCAB_SIZE

OTHER = TransformTask(op="caesar3", max_len=6, length_extra=2)
SEQ = SequenceTask(rule="arith")
SPECS: list[TaskSpec] = [SPEC, OTHER, SEQ]
VALIDATOR = ExperienceValidator(SPECS)
POLICY = ControllerPolicy(
    min_skill_evidence=20,
    min_train_evidence=30,
    skill=SkillPolicy(min_examples=20),
    skill_validation_size=40,
    steps_per_attempt=10,
    max_steps_per_event=20,
)
M1 = ModelRef(kind="neural", name="m", checkpoint_id="c1", weights_digest="d1")
M2 = ModelRef(kind="neural", name="m", checkpoint_id="c2", weights_digest="d2")


def _ctl(tmp_path: Path, policy: ControllerPolicy = POLICY) -> LearningController:
    return LearningController(KnowledgeBase(tmp_path / "kb.db"), policy, SPECS)


def _records(
    spec: TaskSpec = SPEC, n: int = 40, mislabelled: int = 0, correct: bool = False
) -> list[Experience]:
    out = []
    for ex in examples("train", n, spec):
        pred = ex.target if correct else ex.target[::-1]
        out.append(VALIDATOR.validate(make_exp(ex, "train", spec, prediction=pred)))
    for ex in examples("val", mislabelled, spec):  # val prompts claiming to be train data
        out.append(VALIDATOR.validate(make_exp(ex, "train", spec, prediction=ex.target)))
    return out


def _m(task: str, k: int, model: ModelRef = M1, n: int = 100, split: str = "val") -> Measurement:
    return Measurement(
        task_id=task, split=split, k=k, n=n, dataset_version=f"ds-{task}", model_node=model.node
    )


# ---------------------------------------------------------------- STORE / REJECT
def test_screen_admits_verified_and_rejects_failed_validation(tmp_path: Path) -> None:
    c = _ctl(tmp_path)
    recs = _records(mislabelled=3)
    decisions = c.screen(recs, "test")
    assert [d.type for d in decisions] == ["REJECT", "STORE"]
    assert decisions[0].rule == "reject/failed-validation"
    assert decisions[0].measurements["not_verified"] == 3
    eligible = c.eligible(SPEC.task_id)
    assert len(eligible) == 40 and all(e.is_verified for e in eligible)
    assert c.kb.episodic.count() == 43  # rejected records are kept as observations


def test_unreliable_batch_is_quarantined(tmp_path: Path) -> None:
    c = _ctl(tmp_path, POLICY.model_copy(update={"min_batch_reliability": 0.95}))
    decisions = c.screen(_records(n=40, mislabelled=5), "noisy")  # reliability 40/45
    assert [d.rule for d in decisions] == ["reject/failed-validation", "reject/unreliable-batch"]
    assert c.eligible(SPEC.task_id) == []


def test_decision_log_is_append_only_chained_and_deterministic(tmp_path: Path) -> None:
    a, b = _ctl(tmp_path / "a"), _ctl(tmp_path / "b")
    ids_a = [d.id for d in a.screen(_records(mislabelled=2), "x")]
    ids_b = [d.id for d in b.screen(_records(mislabelled=2), "x")]
    assert ids_a == ids_b  # same inputs, same rules -> same decisions
    a.log.verify_chain()
    second = a.log.all()[1]
    assert second.parent == ids_a[0]
    with pytest.raises(AppendOnlyError):
        a.kb.store.execute("UPDATE decisions SET rule='x'")
    with pytest.raises(AppendOnlyError):
        a.kb.store.execute("DELETE FROM decisions")


# ---------------------------------------------------------------- EXTRACT / UPDATE
def test_extract_then_update(tmp_path: Path) -> None:
    c = _ctl(tmp_path)
    val = examples("val", 40)
    first = c.consider_skill(SPEC, val)
    assert first.rule == "skill/insufficient-evidence"
    c.screen(_records(), "s0")
    ext = c.consider_skill(SPEC, val)
    assert ext.type == "EXTRACT" and ext.measurements["approved"]
    [skill] = c.kb.skills.for_task(SPEC.task_id)
    assert skill.procedure.steps == ("reverse",)
    upd = c.consider_skill(SPEC, val)
    assert upd.type == "UPDATE" and upd.rule == "update/reverified"
    assert c.kb.skills.for_task(SPEC.task_id)[0].status == "approved"


def test_wrong_approved_skill_is_deprecated_and_reinduced(tmp_path: Path) -> None:
    c = _ctl(tmp_path)
    c.screen(_records(), "s0")
    wrong = Skill(
        name="wrong",
        description="sorts instead of reversing",
        preconditions=(),
        applicability={"task_ids": [SPEC.task_id]},
        required_inputs="tokens",
        procedure=StringProgram(steps=("sort",), alphabet=SPEC.alphabet, n_prefix=1),
        expected_outputs="tokens",
        provenance=SkillProvenance(induced_by="test", source="test", evidence_count=0),
    )
    lib = c.kb.skills
    s = lib.propose(wrong, [])
    fake = ValidationRecord(
        split="val",
        task_id=SPEC.task_id,
        n=20,
        passed=20,
        interval=(0.8, 1.0),
        dataset_version="x",
        evaluator="test",
    )
    lib.validate(s.id, fake, POLICY.skill)
    lib.approve(s.id, "test setup")
    d = c.consider_skill(SPEC, examples("val", 40))
    assert d.type == "EXTRACT" and d.rule == "extract/after-deprecation"
    assert lib.get(s.id).status == "deprecated"  # type: ignore[union-attr]
    upd = c.log.get(d.refers_to[0])
    assert upd is not None and upd.rule == "update/deprecated"
    [approved] = lib.for_task(SPEC.task_id)
    assert approved.procedure.steps == ("reverse",)


def test_no_inducer_family_and_leakage_guards(tmp_path: Path) -> None:
    c = _ctl(tmp_path)
    assert c.consider_skill(SEQ, examples("val", 5, SEQ)).rule == "skill/no-inducer"
    with pytest.raises(LeakageError):
        c.consider_skill(SPEC, examples("test", 5))
    with pytest.raises(LeakageError):
        c.decide_adaptation(SPEC, _m(SPEC.task_id, 0, split="test"))


# ---------------------------------------------------------------- ADAPT
def test_adaptation_rules(tmp_path: Path) -> None:
    c = _ctl(tmp_path)
    assert c.decide_adaptation(SPEC, _m(SPEC.task_id, 0)).rule == "adapt/insufficient-evidence"
    c.screen(_records(), "s0")
    assert c.decide_adaptation(SPEC, _m(SPEC.task_id, 99)).rule == "adapt/already-competent"
    d = c.decide_adaptation(SPEC, _m(SPEC.task_id, 10))
    assert d.type == "ADAPT" and d.measurements["strategies"] == ["naive"]  # nothing to replay
    a = d.assessment
    assert a is not None
    assert a.novelty.value == 1.0  # every admitted attempt was wrong
    assert a.reliability.value == 1.0 and a.repeatability.value == 40
    assert a.expected_value.value == pytest.approx(0.85)
    assert a.transfer.value == 0 and a.interference_risk.value == 0
    no = ControllerPolicy(**(POLICY.model_dump() | {"adapt_when_skill_available": False}))
    c2 = LearningController(c.kb, no, SPECS)
    c2.consider_skill(SPEC, examples("val", 40))
    assert c2.decide_adaptation(SPEC, _m(SPEC.task_id, 10)).rule == "adapt/skill-covers"


def _adapt_ready(tmp_path: Path) -> tuple[LearningController, Decision]:
    c = _ctl(tmp_path)
    c.screen(_records(), "s0")
    c.screen(_records(OTHER), "s1")
    return c, c.decide_adaptation(SPEC, _m(SPEC.task_id, 0))


def test_review_consolidates_then_rolls_back_harm(tmp_path: Path) -> None:
    c, d = _adapt_ready(tmp_path)
    plan = c.plan(d, "naive", 1)
    assert plan is not None and c.plan(d, "naive", 3) is None
    train, rehearsal = c.training_data(plan)
    assert len(train) == 40 and rehearsal == []
    r = c.review(
        d,
        plan,
        {SPEC.task_id: _m(SPEC.task_id, 0)},
        {SPEC.task_id: _m(SPEC.task_id, 90, M2)},
        M1,
        M2,
        lambda ref: ref,
    )
    assert r.type == "CONSOLIDATE" and c.protected() == {SPEC.task_id: 0.9}

    # a second task: naive harms the protected one -> rollback, then naive is skipped
    d2 = c.decide_adaptation(OTHER, _m(OTHER.task_id, 0))
    assert d2.measurements["strategies"] == ["naive", "replay"]
    plan2 = c.plan(d2, "naive", 1)
    assert plan2 is not None
    restored: list[ModelRef] = []

    def restore(ref: ModelRef) -> ModelRef:
        restored.append(ref)
        return ref

    before = {SPEC.task_id: _m(SPEC.task_id, 90, M2), OTHER.task_id: _m(OTHER.task_id, 0, M2)}
    after = {SPEC.task_id: _m(SPEC.task_id, 10), OTHER.task_id: _m(OTHER.task_id, 95)}
    rb = c.review(d2, plan2, before, after, M2, M1, restore)
    assert rb.type == "ROLLBACK" and rb.rule == "rollback/protected-harm"
    assert restored == [M2]
    assert c.strategies() == ["replay"]
    plan3 = c.plan(d2, "replay", 2)
    assert plan3 is not None and plan3.rehearsal_tasks == (SPEC.task_id,)
    _, rehearsal = c.training_data(plan3)
    assert len(rehearsal) == 40 and {e.task_id for e in rehearsal} == {SPEC.task_id}


def test_review_rolls_back_without_gain_and_checks_restore(tmp_path: Path) -> None:
    c, d = _adapt_ready(tmp_path)
    plan = c.plan(d, "naive", 1)
    assert plan is not None
    same = {SPEC.task_id: _m(SPEC.task_id, 5)}
    r = c.review(d, plan, same, same, M1, M2, lambda ref: ref)
    assert r.type == "ROLLBACK" and r.rule == "rollback/no-gain"
    with pytest.raises(RuntimeError, match="rollback failed"):
        c.review(d, plan, same, same, M1, M2, lambda ref: M2)
    with pytest.raises(LeakageError):
        c.review(
            d,
            plan,
            same,
            {SPEC.task_id: _m(SPEC.task_id, 5, split="test")},
            M1,
            M2,
            lambda ref: ref,
        )


def test_training_data_refuses_non_train(tmp_path: Path) -> None:
    c = _ctl(tmp_path)
    # val records labelled as val are verified, admitted, but never offered for training
    val = [
        VALIDATOR.validate(make_exp(ex, "val", SPEC, prediction=ex.target))
        for ex in examples("val", 10)
    ]
    c.screen([*_records(), *val], "s0")
    plan = AdaptPlan(
        task_id=SPEC.task_id, strategy="naive", steps=1, attempt=1, replay_fraction=0.5
    )
    train, _ = c.training_data(plan)
    assert len(train) == 40


# ---------------------------------------------------------------- neural learner
def test_neural_learner_rollback_is_bit_identical(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = TransformerConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=32)
    model = build_model(cfg, VOCAB_SIZE)
    learner = NeuralLearner(
        model,
        CheckpointManager(tmp_path / "ck"),
        torch.device("cpu"),
        name="t",
        optim=OptimConfig(lr=1e-2),
        schedule=ScheduleConfig(),
        batch_size=8,
        max_target_len=10,
    )
    pre = learner.snapshot("pre")
    plan = AdaptPlan(
        task_id=SPEC.task_id, strategy="naive", steps=5, attempt=1, replay_fraction=0.5
    )
    report = learner.adapt(plan, examples("train", 20), [], seed=0)
    assert report["steps"] == 5 and report["weight_change"]["l2"] > 0
    with pytest.raises(RuntimeError, match="snapshot"):
        learner.ref()
    cand = learner.snapshot("cand")
    assert cand.weights_digest != pre.weights_digest
    back = learner.restore(pre)
    assert back.weights_digest == pre.weights_digest == weights_digest(model)
    assert learner.measure(examples("val", 5)) >= 0
    assert len(learner.attempt(examples("val", 3))) == 3
    with pytest.raises(ValueError, match="rehearsal"):
        learner.adapt(plan.model_copy(update={"strategy": "replay"}), examples(), [], seed=0)
