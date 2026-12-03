import json
from pathlib import Path

import pytest
import torch
from torch import nn

from synapse.core.device import (
    MemoryBudgetError,
    check_memory_budget,
    gpu_snapshot,
    param_state_bytes,
    resolve_device,
    resolve_dtype,
)
from synapse.core.provenance import git_state
from synapse.core.tracking import JsonlTracker, MlflowTracker, flatten


def test_jsonl_tracker(tmp_path: Path) -> None:
    t = JsonlTracker(tmp_path)
    t.log_params({"a": {"b": 1}})
    t.log_metrics({"loss": 0.5}, step=1)
    t.log_metrics({"loss": 0.25, "acc": 1}, step=2)
    with pytest.raises(TypeError):
        t.log_metrics({"bad": "x"}, step=3)  # type: ignore[dict-item]
    t.close("completed")
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(r["step"], r["loss"]) for r in rows] == [(1, 0.5), (2, 0.25)]
    assert json.loads((tmp_path / "params.json").read_text()) == {"a": {"b": 1}}


def test_flatten() -> None:
    assert flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}


def test_mlflow_tracker_matches_jsonl(tmp_path: Path) -> None:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    t = MlflowTracker(uri, "exp", "run1", tmp_path / "art", tags={"seed": "1"})
    t.log_params({"model": {"hidden": 8}})
    for step, v in enumerate([1.0, 0.5, 0.25]):
        t.log_metrics({"loss": v}, step)
    t.close("completed")

    import mlflow

    client = mlflow.MlflowClient(tracking_uri=uri)
    run = client.get_run(t.run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["model.hidden"] == "8"
    assert run.data.tags["seed"] == "1"
    hist = client.get_metric_history(t.run_id, "loss")
    assert [(m.step, m.value) for m in sorted(hist, key=lambda m: m.step)] == [
        (0, 1.0),
        (1, 0.5),
        (2, 0.25),
    ]


def test_device_resolution() -> None:
    assert resolve_device("cpu").type == "cpu"
    assert resolve_dtype("fp32", torch.device("cpu")) == torch.float32
    with pytest.raises(ValueError):
        resolve_dtype("fp16", torch.device("cpu"))
    assert gpu_snapshot(torch.device("cpu")) == {}


def test_param_state_bytes() -> None:
    m = nn.Linear(10, 10)  # 110 fp32 params
    assert param_state_bytes(m, optimizer_slots=2) == 110 * 4 * 4


@pytest.mark.gpu
def test_gpu_memory_budget_and_snapshot() -> None:
    dev = torch.device("cuda")
    check_memory_budget(1 << 20, dev)
    with pytest.raises(MemoryBudgetError):
        check_memory_budget(1 << 40, dev)
    snap = gpu_snapshot(dev)
    assert snap["gpu.mem_total_mib"] > 0


def test_git_state_outside_repo(tmp_path: Path) -> None:
    assert git_state(tmp_path).available is False
