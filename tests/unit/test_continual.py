import numpy as np
import pytest
import torch

from synapse.neural.continual import EWC, ReservoirBuffer
from synapse.neural.models import TransformerConfig, build_model
from synapse.tasks.data import Example, TaskStream
from synapse.tasks.families import TransformTask
from synapse.tasks.vocab import VOCAB_SIZE


def _ex(i: int) -> Example:
    return Example("t", (i,), (i,))


def test_reservoir_capacity_and_uniformity() -> None:
    counts = np.zeros(100)
    for trial in range(400):
        buf = ReservoirBuffer(10, np.random.default_rng(trial))
        buf.add([_ex(i) for i in range(100)])
        assert len(buf) == 10 and buf.seen == 100
        for ex in buf.items:
            counts[ex.prompt[0]] += 1
    # each item is kept with probability 10/100 -> expected 40 per item over 400 trials
    assert counts.mean() == pytest.approx(40)
    assert counts[:50].mean() == pytest.approx(counts[50:].mean(), rel=0.15)


def test_reservoir_sample_and_counts() -> None:
    buf = ReservoirBuffer(5, np.random.default_rng(0))
    assert buf.sample(3) == []
    buf.add([Example("a", (1,), (1,)), Example("b", (2,), (2,))])
    assert len(buf.sample(7)) == 7
    assert buf.task_counts() == {"a": 1, "b": 1}
    with pytest.raises(ValueError):
        ReservoirBuffer(0, np.random.default_rng())


def test_ewc_penalty_behaviour() -> None:
    torch.manual_seed(0)
    cfg = TransformerConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=32)
    model = build_model(cfg, VOCAB_SIZE)
    ewc = EWC(lam=10.0)
    assert float(ewc.penalty(model)) == 0.0
    stats = ewc.consolidate(
        model, TaskStream([TransformTask(op="reverse")], 0).sample(8), torch.device("cpu")
    )
    assert stats["fisher_sum"] > 0
    assert all((f >= 0).all() for f in ewc.anchors[0][0].values())
    assert float(ewc.penalty(model)) == pytest.approx(0.0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1)
    moved = float(ewc.penalty(model))
    assert moved > 0
    ewc2 = EWC(lam=10.0)
    ewc2.load_state(ewc.state(), torch.device("cpu"))
    assert float(ewc2.penalty(model)) == pytest.approx(moved)
    assert all(p.grad is None for p in model.parameters())  # consolidate leaves no grads
