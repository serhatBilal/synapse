import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import torch

from synapse.core.config import ExperimentConfig, StrictModel
from synapse.experiments.base import Experiment, RunContext, register_experiment
from synapse.experiments.runner import (
    ProvenanceError,
    reproduce_run,
    resume_run,
    run_experiment,
)


def _config(tmp_path: Path, **overrides: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "smoke_test",
        "experiment": "smoke_regression",
        "runs_dir": str(tmp_path / "runs"),
        "device": {"device": "cpu"},
        "reproducibility": {"seeds": [42, 123], "allow_dirty_git": True},
        "tracking": {"mlflow": False},
        "checkpoint": {"every_n_steps": 20, "keep_last": None},
        "params": {"steps": 60, "log_every": 10},
    }
    for key, value in overrides.items():
        data[key] = {**data[key], **value} if isinstance(value, dict) else value
    return ExperimentConfig.model_validate(data)


def test_sweep_learns_and_records(tmp_path: Path) -> None:
    results = run_experiment(_config(tmp_path))
    assert [r.seed for r in results] == [42, 123]
    for r in results:
        assert r.status == "completed"
        # learning is measured against a trivial baseline, not assumed
        assert r.summary["eval_mse"] < 0.5 * r.summary["baseline_mse"]
        for f in (
            "config.yaml",
            "run.json",
            "env.json",
            "params.json",
            "metrics.jsonl",
            "events.log",
            "summary.json",
        ):
            assert (r.run_dir / f).is_file(), f
        info = json.loads((r.run_dir / "run.json").read_text())
        assert info["status"] == "completed" and info["seed"] == r.seed
        steps = [
            json.loads(x)["step"] for x in (r.run_dir / "metrics.jsonl").read_text().splitlines()
        ]
        assert steps[:6] == [10, 20, 30, 40, 50, 60]
        assert len(list((r.run_dir / "checkpoints").iterdir())) == 3
    assert results[0].summary["weights_sha256"] != results[1].summary["weights_sha256"]


def test_reproduce_is_bit_identical(tmp_path: Path) -> None:
    (first,) = run_experiment(_config(tmp_path, reproducibility={"seeds": [7]}))
    (again,) = reproduce_run(first.run_dir)
    assert again.run_dir != first.run_dir
    assert again.summary == first.summary


def test_resume_matches_uninterrupted(tmp_path: Path) -> None:
    (full,) = run_experiment(_config(tmp_path, reproducibility={"seeds": [5]}))
    # Simulate a crash after step 20: copy the run, drop later checkpoints, mark as running.
    crashed = tmp_path / "crashed"
    shutil.copytree(full.run_dir, crashed)
    for d in (crashed / "checkpoints").iterdir():
        if not d.name.endswith("00000020"):
            shutil.rmtree(d)
    info = json.loads((crashed / "run.json").read_text())
    info["status"] = "running"
    (crashed / "run.json").write_text(json.dumps(info))

    resumed = resume_run(crashed)
    assert resumed.status == "completed"
    assert resumed.summary["weights_sha256"] == full.summary["weights_sha256"]
    assert json.loads((crashed / "run.json").read_text())["resumes"]


def test_resume_refuses_completed(tmp_path: Path) -> None:
    (r,) = run_experiment(_config(tmp_path, reproducibility={"seeds": [1]}))
    with pytest.raises(ProvenanceError):
        resume_run(r.run_dir)


class _NoParams(StrictModel):
    pass


@register_experiment("_test_failing")
class _Failing(Experiment):
    Params = _NoParams

    def run(self, ctx: RunContext) -> dict[str, Any]:
        ctx.log_metrics({"x": 1.0}, 1)
        raise RuntimeError("boom")


def test_failure_is_recorded(tmp_path: Path) -> None:
    cfg = _config(tmp_path, experiment="_test_failing", reproducibility={"seeds": [1]}, params={})
    cfg = cfg.model_copy(update={"params": {}})
    with pytest.raises(RuntimeError, match="boom"):
        run_experiment(cfg)
    (run_dir,) = (tmp_path / "runs" / "smoke_test").glob("*/seed_1")
    assert json.loads((run_dir / "run.json").read_text())["status"] == "failed"
    assert (run_dir / "error.txt").is_file()


def test_invalid_params_fail_before_any_directory(tmp_path: Path) -> None:
    with pytest.raises(Exception):  # noqa: B017
        run_experiment(_config(tmp_path, params={"stepz": 3}))
    assert not (tmp_path / "runs").exists()


def test_dirty_tree_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], cwd=repo, check=True)
    (repo / "a.txt").write_text("1")
    subprocess.run([*git, "add", "."], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-qm", "init"], cwd=repo, check=True)
    monkeypatch.chdir(repo)
    strict = _config(tmp_path, reproducibility={"seeds": [1], "allow_dirty_git": False})
    (ok,) = run_experiment(strict)  # clean tree: allowed, commit recorded
    assert json.loads((ok.run_dir / "run.json").read_text())["git"]["commit"]
    (repo / "a.txt").write_text("2")
    with pytest.raises(ProvenanceError):
        run_experiment(strict)
    allowed = _config(tmp_path, reproducibility={"seeds": [2], "allow_dirty_git": True})
    (r,) = run_experiment(allowed)
    assert "+2" in (r.run_dir / "git_diff.patch").read_text()


def test_mlflow_mirror(tmp_path: Path) -> None:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    (r,) = run_experiment(
        _config(
            tmp_path, reproducibility={"seeds": [3]}, tracking={"mlflow": True, "mlflow_uri": uri}
        )
    )
    import mlflow

    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("smoke_test")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1 and runs[0].info.status == "FINISHED"
    assert runs[0].data.tags["seed"] == "3"
    jsonl = [json.loads(x) for x in (r.run_dir / "metrics.jsonl").read_text().splitlines()]
    hist = client.get_metric_history(runs[0].info.run_id, "train/loss")
    assert sorted((m.step, m.value) for m in hist) == [
        (row["step"], row["train/loss"]) for row in jsonl if "train/loss" in row
    ]


@pytest.mark.gpu
def test_gpu_reproducible_and_resumable(tmp_path: Path) -> None:
    cfg = _config(tmp_path, device={"device": "cuda"}, reproducibility={"seeds": [11]})
    (a,) = run_experiment(cfg)
    (b,) = reproduce_run(a.run_dir)
    assert a.summary == b.summary
    assert (
        json.loads((a.run_dir / "summary.json").read_text())["resources"]["gpu.mem_total_mib"] > 0
    )
    assert torch.cuda.is_available()
