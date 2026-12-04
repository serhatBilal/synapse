from pathlib import Path
from typing import Any

import pytest

from synapse.core.config import ExperimentConfig
from synapse.experiments.runner import RunResult, run_experiment
from synapse.knowledge.base import KnowledgeBase

TASKS = [
    {"family": "transform", "op": "reverse", "max_len": 5, "length_extra": 2},
    {"family": "compose", "outer": "rotate1", "inner": "caesar3", "max_len": 5, "length_extra": 2},
    {"family": "sequence", "rule": "arith", "holdout_theta": [3]},
]
MODELS = {
    "transformer": {
        "kind": "transformer",
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 2,
        "d_ff": 64,
        "max_seq_len": 32,
    },
    "mlp": {"kind": "mlp", "hidden": [64], "max_prompt_len": 9, "max_target_len": 8},
}
COLLECT = {
    "tasks": TASKS,
    "examples": {"train": 60, "val": 30, "test": 30, "test_length": 20, "test_theta": 20},
    "skill_policy": {"min_examples": 50, "min_accuracy": 1.0},
    "skill_validation_size": 60,
    "skill_test_size": 60,
}


def _run(
    tmp_path: Path, name: str, experiment: str, params: dict[str, Any], every: int | None = None
) -> RunResult:
    cfg = ExperimentConfig.model_validate(
        {
            "name": name,
            "experiment": experiment,
            "runs_dir": str(tmp_path / "runs"),
            "device": {"device": "cpu"},
            "reproducibility": {"seeds": [0], "allow_dirty_git": True},
            "tracking": {"mlflow": False},
            "checkpoint": {"every_n_steps": every, "keep_last": 1},
            "params": params,
        }
    )
    [result] = run_experiment(cfg)
    assert result.status == "completed", (result.run_dir / "error.txt").read_text()
    return result


def _source(tmp_path: Path, model: str) -> RunResult:
    return _run(
        tmp_path,
        f"src_{model}",
        "multitask",
        {
            "model": MODELS[model],
            "train_tasks": TASKS,
            "steps": 40,
            "batch_size": 16,
            "eval_every": 20,
            "eval_size": 20,
        },
        every=40,
    )


@pytest.mark.parametrize("model", ["transformer", "mlp"])
def test_collect_end_to_end(tmp_path: Path, model: str) -> None:
    src = _source(tmp_path, model)
    res = _run(tmp_path, "collect", "collect", {**COLLECT, "source_run": str(src.run_dir.parent)})
    s = res.summary
    # greedy == teacher-forced was asserted inside the run for every task/split
    assert s["model"]["checkpoint_id"] and s["model"]["weights_digest"]
    assert set(s["collection"]) >= {
        "train/transform/reverse",
        "test_theta/sequence/arith",
        "test_length/compose/rotate1.caesar3",
    }
    assert s["store_counts"]["experiences"] == 60 * 3 + 30 * 6 + 20 * 3
    # Induction reads the verified outputs, not the (barely trained) model's predictions.
    rev = s["skills"]["transform/reverse"]["skills"]
    assert [k["status"] for k in rev] == ["approved"] and rev[0]["test_accuracy"] == 1.0
    comp = s["skills"]["compose/rotate1.caesar3"]["skills"]
    assert sum(k["status"] == "approved" for k in comp) == 1
    assert "sequence/arith" not in s["skills"]  # no inducer for this family yet

    with KnowledgeBase(res.run_dir / "knowledge.db") as kb:
        for stmt in kb.semantic.current("verified"):
            trace = kb.trace(stmt.node)
            m = s["model"]
            node = f"checkpoint:{m['checkpoint_id']}@{m['weights_digest'][:16]}"
            assert trace.of_kind("checkpoint") == [node]
            assert trace.of_kind("run") == [f"run:{res.run_id}"]
        approved = kb.skills.current("approved")
        assert all(sk.last_verification == "passed" for sk in approved)
        assert all(kb.trace(sk.node).of_kind("experience") for sk in approved)
        # skill evidence comes from train-split experiences only
        for sk in approved:
            for node in kb.trace(sk.node).of_kind("experience"):
                exp = kb.episodic.get(node.removeprefix("experience:"))
                assert exp is not None and exp.split == "train"


def test_collect_is_reproducible(tmp_path: Path) -> None:
    src = _source(tmp_path, "transformer")
    params = {**COLLECT, "source_run": str(src.run_dir)}
    a = _run(tmp_path, "collect_a", "collect", params)
    b = _run(tmp_path, "collect_b", "collect", params)
    # run ids differ, so provenance differs; content must match otherwise
    assert a.summary["collection"] == b.summary["collection"]
    assert a.summary["skills"] == b.summary["skills"]
    # experience ids identify the interaction (not the recording run): identical sets
    ids = []
    for r in (a, b):
        with KnowledgeBase(r.run_dir / "knowledge.db") as kb:
            ids.append({e.id for e in kb.episodic.query()})
    assert ids[0] == ids[1] and len(ids[0]) == a.summary["store_counts"]["experiences"]


def test_collect_report(tmp_path: Path) -> None:
    from synapse.evaluation.report import write_report

    res = _run(tmp_path, "obs", "collect", COLLECT)
    text = write_report([res.run_dir.parent], tmp_path / "r.md").read_text()
    assert "## Experience collection (Phase 2)" in text
    assert "| transform/reverse | reverse | approved |" in text


def test_collect_observation_only(tmp_path: Path) -> None:
    res = _run(tmp_path, "obs", "collect", COLLECT)
    s = res.summary
    assert s["model"]["kind"] == "none" and s["statements"] == 0
    assert "exact_match" not in s["collection"]["train/transform/reverse"]
    assert s["skills"]["transform/reverse"]["skills"][0]["status"] == "approved"
    with KnowledgeBase(res.run_dir / "knowledge.db") as kb:
        assert all(e.prediction is None for e in kb.episodic.query(split="train"))
