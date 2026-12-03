import os

# Before torch initialises CUDA: required for deterministic cuBLAS.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import pytest
import torch

requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(requires_gpu)
