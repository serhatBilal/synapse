from pathlib import Path
from typing import Any

import pytest

from synapse.controller.decisions import DecisionLog
from synapse.core.config import ExperimentConfig
from synapse.experiments.runner import RunResult, run_experiment
from synapse.knowledge.base import KnowledgeBase

TASKS = [
    {"family": "transform", "op": "reverse", "max_len": 5, "length_extra": 2},
    {"family": "transform", "op": "caesar3", "max_len": 5, "length_extra": 2},
    {"family": "sequence", "rule": "arith"},
]
PARAMS: dict[str, Any] = {
    "model": {
        "kind": "transformer",
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 2,
        "d_ff": 64,
        "max_seq_len": 32,
    },
    "tasks": TASKS,
    "stream": ["transform/reverse", "transform/caesar3", "sequence/arith", "transform/reverse"],
    "experience": {"train": 120, "val": 20, "mislabelled": 5},
    "batch_size": 32,
    "optim": {"lr": 0.003},
    "decision_val_size": 40,
    "test_size": 40,
    "policy": {
        "min_skill_evidence": 50,
        "skill": {"min_examples": 50},
        "skill_validation_size": 60,
        "min_train_evidence": 100,
        "steps_per_attempt": 40,
        "max_steps_per_event": 80,
        "min_gain": 0.05,
    },
}


def _run(tmp_path: Path, mode: str) -> RunResult:
    cfg = ExperimentConfig.model_validate(
        {
            "name": f"ctl_{mode}",
            "experiment": "controlled",
            "runs_dir": str(tmp_path / "runs"),
            "device": {"device": "cpu"},
            "reproducibility": {"seeds": [0], "allow_dirty_git": True},
            "tracking": {"mlflow": False},
            "checkpoint": {"keep_last": None},
            "params": PARAMS | {"mode": mode},
        }
    )
    [result] = run_experiment(cfg)
    assert result.status == "completed", (result.run_dir / "error.txt").read_text()
    return result


@pytest.mark.parametrize("mode", ["controlled", "naive"])
def test_controlled_experiment(tmp_path: Path, mode: str) -> None:
    res = _run(tmp_path, mode)
    s = res.summary
    assert len(s["R_test"]) == len(PARAMS["stream"]) + 1
    counts = s["decision_counts"]
    assert counts["REJECT"] == 4  # one batch of mislabelled records per stage
    assert counts["STORE"] >= 8
    assert counts["EXTRACT"] >= 1  # string tasks; arith has no inducer
    with KnowledgeBase(res.run_dir / "knowledge.db") as kb:
        log = DecisionLog(kb.store)
        log.verify_chain()
        decisions = log.all()
        assert [d.seq for d in decisions] == list(range(1, len(decisions) + 1))
        assert s["store_counts"]["decisions"] == len(decisions)
        # mislabelled records are stored but never admitted
        rejected = kb.store.execute(
            "SELECT COUNT(*) FROM experiences WHERE verification='rejected'"
        ).fetchone()[0]
        assert rejected == 20
        admitted = log.admitted()
        assert all(n.startswith("experience:") for n in admitted)
        for node in admitted:
            exp = kb.episodic.get(node.removeprefix("experience:"))
            assert exp is not None and exp.is_verified
        # every decision measurement is on val data
        for d in decisions:
            for m in (d.measurements.get("before") or {}).values():
                if isinstance(m, dict) and "split" in m:
                    assert m["split"] == "val"
        if mode == "controlled":
            assert counts["ADAPT"] >= 1
            assert counts["CONSOLIDATE"] + counts["ROLLBACK"] >= 1
            for d in log.all("ROLLBACK"):
                assert d.measurements["restored"] == d.measurements["pre"]
        else:
            assert all(d.rule == "baseline/unconditional" for d in log.all("ADAPT"))
            assert counts["ADAPT"] == len(PARAMS["stream"])
            assert counts["ROLLBACK"] == counts["CONSOLIDATE"] == 0
