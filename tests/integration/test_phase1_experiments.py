import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from synapse.core.config import ExperimentConfig
from synapse.evaluation.report import write_report
from synapse.experiments.runner import resume_run, run_experiment

TINY_TF = {
    "kind": "transformer",
    "d_model": 32,
    "n_layers": 2,
    "n_heads": 2,
    "d_ff": 64,
    "max_seq_len": 32,
}
TASKS = [
    {"family": "transform", "op": "reverse", "max_len": 5, "length_extra": 2},
    {"family": "transform", "op": "caesar3", "max_len": 5, "length_extra": 2},
    {"family": "transform", "op": "swap_pairs", "max_len": 5, "length_extra": 2},
]


def _cfg(
    tmp_path: Path, experiment: str, params: dict[str, Any], seeds: list[int] | None = None
) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "name": f"t_{experiment}",
            "experiment": experiment,
            "runs_dir": str(tmp_path / "runs"),
            "device": {"device": "cpu"},
            "reproducibility": {"seeds": seeds or [0], "allow_dirty_git": True},
            "tracking": {"mlflow": False},
            "checkpoint": {"every_n_steps": None, "keep_last": 2},
            "params": params,
        }
    )


def _seq_params(method: str, **kw: Any) -> dict[str, Any]:
    return {
        "model": TINY_TF,
        "tasks": TASKS,
        "method": method,
        "steps_per_task": 30,
        "batch_size": 16,
        "eval_every": 15,
        "eval_size": 40,
        "replay_capacity": 50,
        "ewc_samples": 10,
        **kw,
    }


def test_multitask_runs_and_reports_all_splits(tmp_path: Path) -> None:
    params = {
        "model": TINY_TF,
        "train_tasks": [*TASKS[:2], {"family": "sequence", "rule": "arith", "holdout_theta": [3]}],
        "eval_tasks": [
            {
                "family": "compose",
                "outer": "reverse",
                "inner": "caesar3",
                "max_len": 5,
                "length_extra": 2,
            }
        ],
        "steps": 40,
        "batch_size": 16,
        "eval_every": 20,
        "eval_size": 30,
    }
    (r,) = run_experiment(_cfg(tmp_path, "multitask", params))
    final = r.summary["final"]
    assert set(final) == {
        "test/transform/reverse",
        "test_length/transform/reverse",
        "test/transform/caesar3",
        "test_length/transform/caesar3",
        "test/sequence/arith",
        "test_theta/sequence/arith",
        "test/compose/reverse.caesar3",
    }
    assert all(0.0 <= v["exact_match"] <= 1.0 for v in final.values())
    assert len(r.summary["val_curves"]["val/transform/reverse"]) == 2
    out = write_report([tmp_path / "runs"], tmp_path / "report" / "r.md")
    assert "test_theta/sequence/arith" in out.read_text()


def test_multitask_rejects_duplicate_tasks(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="duplicate"):
        run_experiment(
            _cfg(tmp_path, "multitask", {"model": TINY_TF, "train_tasks": TASKS[:1] * 2})
        )


def test_multitask_rejects_too_long_tasks(tmp_path: Path) -> None:
    params = {"model": {**TINY_TF, "max_seq_len": 8}, "train_tasks": TASKS[:1], "steps": 2}
    with pytest.raises(ValueError, match="max_seq_len"):
        run_experiment(_cfg(tmp_path, "multitask", params))


def test_sequential_all_methods_consistent(tmp_path: Path) -> None:
    results = {}
    for method in ("naive", "replay", "ewc", "joint", "independent"):
        (r,) = run_experiment(_cfg(tmp_path, "sequential", _seq_params(method)))
        assert r.status == "completed"
        results[method] = r.summary
        r_em = np.asarray(r.summary["R_exact_match"])
        assert r_em.shape == (4, 3)
        assert set(r.summary["metrics"]) == {"acc", "learning_acc", "bwt", "fwt", "forgetting"}
        assert len(list((r.run_dir / "checkpoints").iterdir())) == 3  # pinned: never pruned
    # Untrained row and stage-0 row must be identical wherever the procedure is identical.
    ref = results["naive"]["R_token_acc"]
    for method in ("replay", "ewc", "independent", "joint"):
        assert results[method]["R_token_acc"][0] == ref[0], method
        if method == "independent":
            # untrained tasks keep the untrained reference value, by definition
            assert results[method]["R_token_acc"][1][0] == ref[1][0]
            assert results[method]["R_token_acc"][1][1:] == ref[0][1:]
        else:
            assert results[method]["R_token_acc"][1] == ref[1], method
    # Independent: no forgetting by construction.
    ind = np.asarray(results["independent"]["R_token_acc"])
    for j in range(3):
        assert np.allclose(ind[j + 1 :, j], ind[j + 1, j])
    # Replay buffer holds only past-and-present tasks' training data.
    counts = results["replay"]["stages"][-1]["replay_task_counts"]
    assert set(counts) <= {"transform/reverse", "transform/caesar3", "transform/swap_pairs"}
    assert results["ewc"]["stages"][0]["ewc"]["fisher_sum"] > 0

    out = write_report([tmp_path / "runs"], tmp_path / "report" / "seq.md")
    text = out.read_text()
    for method in ("naive", "replay", "ewc", "joint", "independent"):
        assert f"| {method} | acc |" in text
    assert (tmp_path / "report" / "seq_sequential_R.png").is_file()
    assert (tmp_path / "report" / "seq_sequential_curves.png").is_file()


@pytest.mark.parametrize("method", ["replay", "ewc", "independent"])
def test_sequential_resume_matches_uninterrupted(tmp_path: Path, method: str) -> None:
    (full,) = run_experiment(_cfg(tmp_path, "sequential", _seq_params(method)))
    crashed = tmp_path / f"crashed_{method}"
    shutil.copytree(full.run_dir, crashed)
    for d in (crashed / "checkpoints").iterdir():
        if not d.name.startswith("stage0"):
            shutil.rmtree(d)
    info = json.loads((crashed / "run.json").read_text())
    info["status"] = "running"
    (crashed / "run.json").write_text(json.dumps(info))
    resumed = resume_run(crashed)
    assert resumed.summary["R_token_acc"] == full.summary["R_token_acc"]
    assert resumed.summary["metrics"] == full.summary["metrics"]
