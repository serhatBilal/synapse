"""Seeding, determinism and RNG state capture.

Two mechanisms:

* ``seed_everything`` seeds the *global* generators (Python, NumPy, torch CPU/CUDA). Global
  state still matters for e.g. dropout and parameter initialisation.
* ``derive_seed`` / ``numpy_generator`` / ``torch_generator`` give *named, independent*
  streams (``"data/train"``, ``"replay"``...). Adding a new consumer of randomness does not
  shift the streams of existing consumers, which keeps experiments comparable.

``derive_seed`` uses SHA-256 rather than ``hash()``, so it is stable across processes.
"""

from __future__ import annotations

import hashlib
import os
import random
import warnings
from typing import Any

import numpy as np
import torch

CUBLAS_WORKSPACE = ":4096:8"


def configure_determinism(enabled: bool) -> None:
    """Select deterministic kernels. Must run before the first CUDA call to be fully effective."""
    if enabled and os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            warnings.warn(
                "CUDA was initialised before CUBLAS_WORKSPACE_CONFIG was set; cuBLAS "
                "results may not be deterministic. Set the variable before importing "
                "anything that touches CUDA (the synapse CLI does this).",
                stacklevel=2,
            )
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
    torch.use_deterministic_algorithms(enabled)
    torch.backends.cudnn.deterministic = enabled
    torch.backends.cudnn.benchmark = not enabled


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)  # also seeds all CUDA devices


def derive_seed(base_seed: int, *names: str) -> int:
    """Deterministic 63-bit seed for a named sub-stream of ``base_seed``."""
    key = f"{base_seed}/" + "/".join(names)
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


def numpy_generator(base_seed: int, *names: str) -> np.random.Generator:
    return np.random.default_rng(derive_seed(base_seed, *names))


def torch_generator(base_seed: int, *names: str, device: str = "cpu") -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(derive_seed(base_seed, *names))
    return gen


def capture_rng_state() -> dict[str, Any]:
    """Snapshot of all global RNG states, in a form ``torch.load(weights_only=True)`` accepts."""
    np_state = np.random.get_state(legacy=False)
    assert isinstance(np_state, dict)
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": np_state["bit_generator"],
            "key": torch.from_numpy(np_state["state"]["key"].astype(np.int64)),
            "pos": int(np_state["state"]["pos"]),
            "has_gauss": int(np_state["has_gauss"]),
            "gauss": float(np_state["gauss"]),
        },
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np_s = state["numpy"]
    np.random.set_state(
        {
            "bit_generator": np_s["bit_generator"],
            "state": {"key": np_s["key"].numpy().astype(np.uint32), "pos": np_s["pos"]},
            "has_gauss": np_s["has_gauss"],
            "gauss": np_s["gauss"],
        }
    )
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
