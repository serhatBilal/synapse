import random

import numpy as np
import torch

from synapse.core.seeding import (
    capture_rng_state,
    derive_seed,
    numpy_generator,
    restore_rng_state,
    seed_everything,
    torch_generator,
)


def test_derive_seed_stable_and_distinct() -> None:
    assert derive_seed(42, "data", "train") == derive_seed(42, "data", "train")
    seeds = {
        derive_seed(42, "data", "train"),
        derive_seed(42, "data", "test"),
        derive_seed(43, "data", "train"),
        derive_seed(42, "data/train"),
    }
    # "data","train" and "data/train" intentionally map to the same stream
    assert len(seeds) == 3
    assert 0 <= derive_seed(0) < 2**63


def test_derive_seed_is_pinned() -> None:
    # If this changes, all generated datasets change. Update deliberately, never casually.
    assert derive_seed(42, "data", "train") == 7801701400995726419


def test_named_generators_reproducible() -> None:
    a = numpy_generator(1, "s").integers(0, 1000, 10)
    b = numpy_generator(1, "s").integers(0, 1000, 10)
    assert (a == b).all()
    t1 = torch.randn(5, generator=torch_generator(1, "s"))
    t2 = torch.randn(5, generator=torch_generator(1, "s"))
    assert torch.equal(t1, t2)


def test_seed_everything() -> None:
    seed_everything(7)
    a = (random.random(), np.random.rand(), torch.rand(1).item())
    seed_everything(7)
    b = (random.random(), np.random.rand(), torch.rand(1).item())
    assert a == b


def test_rng_capture_restore() -> None:
    seed_everything(3)
    state = capture_rng_state()
    a = (random.random(), np.random.rand(), np.random.randn(), torch.rand(3))
    restore_rng_state(state)
    b = (random.random(), np.random.rand(), np.random.randn(), torch.rand(3))
    assert a[:3] == b[:3]
    assert torch.equal(a[3], b[3])
