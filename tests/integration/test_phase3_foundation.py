from pathlib import Path

import pytest

from foundation_helpers import install_tiny
from synapse.core.config import ExperimentConfig
from synapse.experiments.runner import run_experiment
from synapse.knowledge.base import KnowledgeBase

TASKS = [
    {"family": "transform", "op": "reverse", "max_len": 5, "length_extra": 2},
    {"family": "sequence", "rule": "arith", "holdout_theta": [3]},
    {"family": "induction", "rule": "lookup"},
]


def test_fm_adapt_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install_tiny(tmp_path / "models", monkeypatch)
    cfg = ExperimentConfig.model_validate(
        {
            "name": "fm",
            "experiment": "fm_adapt",
            "runs_dir": str(tmp_path / "runs"),
            "device": {"device": "cpu"},
            "reproducibility": {"seeds": [0], "allow_dirty_git": True},
            "tracking": {"mlflow": False},
            "params": {
                "model": "tiny",
                "tasks": TASKS,
                "adapt_tasks": ["transform/reverse", "sequence/arith"],
                "shots": 2,
                "examples": {"val": 8, "test": 8, "test_length": 4, "test_theta": 4},
                "max_new_tokens": 12,
                "batch_size": 4,
                "consistency_prompts": 4,
                "lora": {"r": 2, "alpha": 4},
                "adaptation": {"steps": 6, "batch_size": 2, "warmup_steps": 0, "log_every": 3},
            },
        }
    )
    [res] = run_experiment(cfg)
    assert res.status == "completed", (res.run_dir / "error.txt").read_text()
    s = res.summary
    assert s["adapter"]["base_unchanged"] and s["consistency"]["adapter_off_matches_base"]
    r = s["results"]
    assert set(r) == {
        "val/transform/reverse",
        "test/transform/reverse",
        "test_length/transform/reverse",
        "val/sequence/arith",
        "test/sequence/arith",
        "test_theta/sequence/arith",
        "val/induction/lookup",
        "test/induction/lookup",
    }
    assert r["val/transform/reverse"]["trained"] and not r["val/induction/lookup"]["trained"]
    n_eval = 8 * 6 + 4 * 2
    assert s["store_counts"]["experiences"] == 2 * n_eval  # base + adapted, same prompts

    base_node = "checkpoint:base@" + s["base_ref"]["weights_digest"][:16]
    with KnowledgeBase(res.run_dir / "knowledge.db") as kb:
        exps = kb.episodic.query()
        assert all(e.is_verified and e.model.kind == "foundation" for e in exps)
        assert {e.split for e in exps} <= {"val", "test", "test_length", "test_theta"}
        adapted = [e for e in exps if e.model.checkpoint_id != "base"]
        assert len(adapted) == n_eval
        # the adapted model's provenance reaches the base model and the training run
        trace = kb.trace(adapted[0].node)
        assert base_node in trace.nodes and f"run:{res.run_id}" in trace.nodes
        for stmt in kb.semantic.current("verified"):
            assert kb.trace(stmt.node).of_kind("checkpoint")
    assert (res.run_dir / "adapters" / s["adapter"]["id"] / "adapter.safetensors").is_file()

    from synapse.evaluation.report import write_report

    text = write_report([res.run_dir.parent], tmp_path / "r.md").read_text()
    assert "## Foundation model: base vs LoRA-adapted (Phase 3)" in text
    assert "| untrained tasks, val | 1 |" in text
