import math

import numpy as np
import pytest
import torch

from synapse.evaluation.evaluator import EvalSet, evaluate, expected_calibration_error
from synapse.evaluation.metrics import aggregate, continual_metrics, steps_to_threshold
from synapse.tasks.data import Batch, make_eval_set
from synapse.tasks.families import TransformTask
from synapse.tasks.vocab import VOCAB_SIZE


def test_metrics_hand_computed() -> None:
    # rows: before training, after task 0, after task 1, after task 2
    r = np.array(
        [
            [0.0, 0.1, 0.0],
            [0.9, 0.2, 0.1],
            [0.5, 0.8, 0.3],
            [0.4, 0.6, 1.0],
        ]
    )
    m = continual_metrics(r)
    assert m["acc"] == pytest.approx((0.4 + 0.6 + 1.0) / 3)
    assert m["learning_acc"] == pytest.approx((0.9 + 0.8 + 1.0) / 3)
    assert m["bwt"] == pytest.approx(((0.4 - 0.9) + (0.6 - 0.8)) / 2)
    assert m["fwt"] == pytest.approx(((0.2 - 0.1) + (0.3 - 0.0)) / 2)
    assert m["forgetting"] == pytest.approx(((0.9 - 0.4) + (0.8 - 0.6)) / 2)


def test_metrics_edge_cases() -> None:
    perfect = np.vstack([np.zeros(3), np.tril(np.ones((3, 3)))])
    m = continual_metrics(perfect)
    assert m["acc"] == 1.0 and m["bwt"] == 0.0 and m["forgetting"] == 0.0
    total_forgetting = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    m = continual_metrics(total_forgetting)
    assert m["bwt"] == -1.0 and m["forgetting"] == 1.0 and m["acc"] == pytest.approx(1 / 3)
    single = continual_metrics(np.array([[0.0], [0.7]]))
    assert single["acc"] == 0.7 and math.isnan(single["bwt"])
    with pytest.raises(ValueError):
        continual_metrics(np.zeros((3, 3)))


def test_aggregate() -> None:
    a = aggregate([1.0, 2.0, 3.0])
    assert a["mean"] == 2.0 and a["std"] == 1.0
    assert a["ci_high"] - a["mean"] == pytest.approx(4.302653 / math.sqrt(3), rel=1e-5)
    assert aggregate([5.0])["n"] == 1 and math.isnan(aggregate([5.0])["std"])
    assert aggregate([])["n"] == 0


def test_steps_to_threshold() -> None:
    assert steps_to_threshold([(10, 0.2), (20, 0.95), (30, 0.99)], 0.9) == 20
    assert steps_to_threshold([(10, 0.2)], 0.9) is None


def test_ece() -> None:
    assert expected_calibration_error(torch.ones(10), torch.ones(10)) == pytest.approx(0.0)
    # always 90% confident, 50% correct -> ECE 0.4
    conf = torch.full((10,), 0.9)
    correct = torch.tensor([1, 0] * 5)
    assert expected_calibration_error(conf, correct) == pytest.approx(0.4)


class _Oracle(torch.nn.Module):
    """Predicts the ground truth, optionally corrupting the last real token."""

    def __init__(self, corrupt_last: bool = False) -> None:
        super().__init__()
        self.corrupt_last = corrupt_last

    def target_logits(self, batch: Batch) -> torch.Tensor:
        target = batch.target.clone()
        if self.corrupt_last:
            last = batch.target_mask.sum(1) - 1
            rows = torch.arange(len(target))
            target[rows, last] = (target[rows, last] + 1) % VOCAB_SIZE
        return torch.nn.functional.one_hot(target, VOCAB_SIZE).float() * 50.0


def test_evaluator_against_oracles() -> None:
    examples = make_eval_set(TransformTask(op="reverse"), "test", 100, 0)
    es = EvalSet("rev", examples, torch.device("cpu"), batch_size=32)
    perfect = evaluate(_Oracle(), es)
    assert perfect.exact_match == 1.0 and perfect.token_acc == 1.0
    assert perfect.nll < 1e-6 and perfect.ece < 1e-6 and perfect.n == 100
    wrong = evaluate(_Oracle(corrupt_last=True), es)
    assert wrong.exact_match == 0.0
    n_tokens = sum(len(e.target) for e in examples)
    assert wrong.token_acc == pytest.approx(1 - 100 / n_tokens)
    assert wrong.ece > 0.0


def test_eval_set_rejects_empty() -> None:
    with pytest.raises(ValueError):
        EvalSet("x", [], torch.device("cpu"))
