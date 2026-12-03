from typing import Any

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from synapse.tasks.data import (
    TaskStream,
    assign_split,
    collate,
    dataset_digest,
    make_eval_set,
    sample_example,
    supported_splits,
)
from synapse.tasks.families import (
    ComposeTask,
    InductionTask,
    SequenceTask,
    TaskSpec,
    TransformTask,
    apply_string_op,
)
from synapse.tasks.vocab import EOS, SEP, VOCAB_SIZE, decode, sym_index

SPECS: list[Any] = [
    *[
        TransformTask(op=op)
        for op in ("reverse", "rotate1", "rotate2", "caesar3", "sort", "swap_pairs")
    ],
    ComposeTask(outer="reverse", inner="caesar3"),
    ComposeTask(outer="sort", inner="swap_pairs"),
    SequenceTask(rule="arith", holdout_theta=(3, 7)),
    SequenceTask(rule="geom", holdout_theta=(5,)),
    SequenceTask(rule="fib"),
    InductionTask(rule="shift", holdout_theta=(4, 9)),
    InductionTask(rule="lookup"),
]


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_id)
def test_reference_solver_is_perfect_on_every_split(spec: Any) -> None:
    for split in supported_splits(spec):
        for ex in make_eval_set(spec, split, 200, seed=0):
            assert spec.solve(ex.prompt) == list(ex.target), (split, decode(ex.prompt))
            assert ex.target[-1] == EOS
            assert all(0 <= t < VOCAB_SIZE for t in ex.prompt + ex.target)
            mp, mt = spec.max_lengths()
            assert len(ex.prompt) <= mp and len(ex.target) <= mt


def test_string_ops() -> None:
    x = [0, 1, 2, 3, 4]
    assert apply_string_op("reverse", x, 16) == [4, 3, 2, 1, 0]
    assert apply_string_op("rotate1", x, 16) == [1, 2, 3, 4, 0]
    assert apply_string_op("rotate2", x, 16) == [2, 3, 4, 0, 1]
    assert apply_string_op("caesar3", [14, 15], 16) == [1, 2]
    assert apply_string_op("sort", [3, 1, 2], 16) == [1, 2, 3]
    assert apply_string_op("swap_pairs", x, 16) == [1, 0, 3, 2, 4]


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.task_id)
def test_splits_are_disjoint_and_consistent(spec: Any) -> None:
    sets = {s: make_eval_set(spec, s, 300, seed=1) for s in supported_splits(spec)}
    for s in ("val", "test"):
        assert all(assign_split(spec.task_id, e.prompt) == s for e in sets[s])
    train = {e.prompt for e in TaskStream([spec], seed=1).sample(2000)}
    assert all(assign_split(spec.task_id, p) == "train" for p in train)
    prompts = {s: {e.prompt for e in v} for s, v in sets.items()}
    names = list(prompts)
    for i, a in enumerate(names):
        assert not (prompts[a] & train) or a == "train"
        for b in names[i + 1 :]:
            assert not prompts[a] & prompts[b], (a, b)


def test_eval_sets_deterministic_and_distinct() -> None:
    spec = TransformTask(op="reverse")
    a, b = make_eval_set(spec, "test", 100, 5), make_eval_set(spec, "test", 100, 5)
    assert a == b and dataset_digest(a) == dataset_digest(b)
    assert len({e.prompt for e in a}) == 100
    assert dataset_digest(make_eval_set(spec, "test", 100, 6)) != dataset_digest(a)


def test_small_space_returns_fewer_unique() -> None:
    # arith mod 5 with 2 prompt terms: 5 * 4 = 20 distinct prompts in total
    spec = SequenceTask(rule="arith", modulus=5, prompt_terms=2)
    test = make_eval_set(spec, "test", 1000, 0)
    assert 0 < len(test) < 20


def _arith_d(prompt: tuple[int, ...], p: int = 31) -> int:
    return (sym_index(prompt[2]) - sym_index(prompt[1])) % p


def test_theta_holdout_never_in_training() -> None:
    spec = SequenceTask(rule="arith", holdout_theta=(3, 7))
    train_d = {_arith_d(e.prompt) for e in TaskStream([spec], seed=0).sample(3000)}
    assert not train_d & {3, 7}
    assert len(train_d) == 28
    theta_d = {_arith_d(e.prompt) for e in make_eval_set(spec, "test_theta", 300, 0)}
    assert theta_d == {3, 7}

    shift = InductionTask(rule="shift", holdout_theta=(4,))
    for e in TaskStream([shift], seed=0).sample(1000):
        k = (sym_index(e.prompt[2]) - sym_index(e.prompt[1])) % 16
        assert k != 4


def test_length_split_is_longer() -> None:
    spec = TransformTask(op="reverse", max_len=8, length_extra=4)
    assert all(9 <= len(e.prompt) - 1 <= 12 for e in make_eval_set(spec, "test_length", 200, 0))
    assert all(len(e.prompt) - 1 <= 8 for e in TaskStream([spec], 0).sample(500))


def test_stream_state_roundtrip() -> None:
    s = TaskStream([TransformTask(op="sort"), SequenceTask(rule="fib")], seed=3)
    s.sample(10)
    state = s.get_state()
    a = s.sample(20)
    s.set_state(state)
    assert s.sample(20) == a


def test_collate_layout() -> None:
    exs = [
        sample_example(spec, "train", np.random.default_rng(i)) for i, spec in enumerate(SPECS[:6])
    ]
    b = collate(exs)
    for i, e in enumerate(exs):
        for j, tok in enumerate(e.target):
            assert b.target[i, j] == tok and b.target_mask[i, j]
            pos = int(b.tgt_pos[i, j])
            # the token at pos is what the model sees when predicting target[j]
            expected = SEP if j == 0 else e.target[j - 1]
            assert int(b.seq[i, pos]) == expected
        assert not b.target_mask[i, len(e.target) :].any()


def test_task_spec_union_and_validation() -> None:
    ta: TypeAdapter[Any] = TypeAdapter(TaskSpec)
    assert isinstance(
        ta.validate_python({"family": "compose", "outer": "sort", "inner": "reverse"}), ComposeTask
    )
    with pytest.raises(ValidationError):
        ta.validate_python({"family": "transform", "op": "nope"})
    with pytest.raises(ValidationError):
        SequenceTask(rule="geom", modulus=30)
    with pytest.raises(ValidationError):
        SequenceTask(rule="fib", holdout_theta=(1,))
    with pytest.raises(ValidationError):
        InductionTask(rule="lookup", holdout_theta=(1,))
    with pytest.raises(ValidationError):
        TransformTask(op="reverse", min_len=6, max_len=4)
    with pytest.raises(ValueError):
        sample_example(
            TransformTask(op="reverse", length_extra=0), "test_length", np.random.default_rng()
        )
