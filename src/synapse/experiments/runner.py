"""Reproducible experiment runner.

Lifecycle of one run::

    validate config + params -> provenance check (git) -> create run dir
    -> write config.yaml / run.json / env.json -> determinism + seeding
    -> experiment.run(ctx) -> summary.json + final status

Run directory layout::

    <runs_dir>/<name>/<sweep_id>/seed_<seed>/
        config.yaml   fully resolved config (re-runnable as-is)
        run.json      identity, seed, status, timings, git state
        env.json      environment fingerprint
        params.json   validated experiment params
        metrics.jsonl one JSON object per logged step
        events.log    human-readable log
        summary.json  experiment summary + resource usage
        checkpoints/  see synapse.core.checkpoint
        git_diff.patch (only if run from a dirty tree with allow_dirty_git)
        error.txt     (only on failure)
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml

from synapse.core.checkpoint import CheckpointManager
from synapse.core.config import ExperimentConfig, config_hash, save_config
from synapse.core.device import gpu_snapshot, resolve_device, resolve_dtype
from synapse.core.logging import close_logger, run_logger
from synapse.core.provenance import GitState, environment_fingerprint, git_state
from synapse.core.seeding import configure_determinism, seed_everything
from synapse.core.tracking import CompositeTracker, JsonlTracker, MlflowTracker, Tracker
from synapse.experiments.base import RunContext, get_experiment


class ProvenanceError(RuntimeError):
    """Code state does not allow a reproducible run (dirty tree, changed commit...)."""


@dataclass
class RunResult:
    run_id: str
    run_dir: Path
    seed: int
    status: str
    summary: dict[str, Any] = field(default_factory=dict)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=str))


def _check_git(state: GitState, allow_dirty: bool) -> None:
    if allow_dirty:
        return
    if not state.available or state.commit is None:
        raise ProvenanceError(
            "not inside a git repository with commits; code version cannot be recorded "
            "(set reproducibility.allow_dirty_git=true to override)"
        )
    if state.dirty:
        raise ProvenanceError(
            "git tree has uncommitted changes; commit them or set "
            "reproducibility.allow_dirty_git=true (the diff will be stored with the run)"
        )


def _make_tracker(
    config: ExperimentConfig, run_dir: Path, run_id: str, tags: dict[str, str]
) -> Tracker:
    trackers: list[Tracker] = [JsonlTracker(run_dir)]
    if config.tracking.mlflow:
        trackers.append(
            MlflowTracker(
                tracking_uri=config.tracking.mlflow_uri,
                experiment_name=config.name,
                run_name=run_id,
                artifact_root=config.runs_dir / "_mlflow_artifacts",
                tags=tags,
            )
        )
    return CompositeTracker(trackers)


def _execute(
    config: ExperimentConfig,
    seed: int,
    run_dir: Path,
    run_info: dict[str, Any],
    git: GitState,
    resumed: bool,
) -> RunResult:
    exp_cls = get_experiment(config.experiment)
    params = exp_cls.Params.model_validate(config.params)
    run_id: str = run_info["run_id"]

    configure_determinism(config.reproducibility.deterministic)
    seed_everything(seed)
    device = resolve_device(config.device.device)
    dtype = resolve_dtype(config.device.precision, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tags = {
        "sweep_id": run_info["sweep_id"],
        "seed": str(seed),
        "config_hash": run_info["config_hash"],
        "git_commit": git.commit or "none",
        "git_dirty": str(git.dirty),
        "experiment": config.experiment,
        "resumed": str(resumed),
    }
    tracker = _make_tracker(config, run_dir, run_id, tags)
    logger = run_logger(run_id, run_dir)
    tracker.log_params(params.model_dump(mode="json"))

    ctx = RunContext(
        config=config,
        params=params,
        seed=seed,
        run_id=run_id,
        run_dir=run_dir,
        config_hash=run_info["config_hash"],
        git_commit=git.commit,
        device=device,
        dtype=dtype,
        tracker=tracker,
        checkpoints=CheckpointManager(run_dir / "checkpoints", config.checkpoint.keep_last),
        logger=logger,
        resumed=resumed,
    )

    run_info.update(status="running", device=str(device), dtype=str(dtype))
    if resumed:
        run_info.setdefault("resumes", []).append({"at": _now(), "git_commit": git.commit})
    else:
        run_info["started_at"] = _now()
    _write_json(run_dir / "run.json", run_info)
    logger.info("run %s started (seed=%d, device=%s, resumed=%s)", run_id, seed, device, resumed)

    t0 = time.perf_counter()
    status, summary = "failed", {}
    try:
        summary = exp_cls().run(ctx)
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception:
        (run_dir / "error.txt").write_text(traceback.format_exc())
        logger.exception("run %s failed", run_id)
        raise
    finally:
        elapsed = time.perf_counter() - t0
        resources = gpu_snapshot(device)
        _write_json(
            run_dir / "summary.json",
            {"status": status, "summary": summary, "duration_s": elapsed, "resources": resources},
        )
        run_info.update(status=status, finished_at=_now())
        run_info["duration_s"] = run_info.get("duration_s", 0.0) + elapsed
        _write_json(run_dir / "run.json", run_info)
        logger.info("run %s %s in %.1fs", run_id, status, elapsed)
        tracker.log_artifact(run_dir / "summary.json")
        tracker.close(status)
        close_logger(logger)
    return RunResult(run_id=run_id, run_dir=run_dir, seed=seed, status=status, summary=summary)


def run_experiment(config: ExperimentConfig) -> list[RunResult]:
    """Run every seed in ``config.reproducibility.seeds`` sequentially in this process."""
    exp_cls = get_experiment(config.experiment)
    exp_cls.Params.model_validate(config.params)  # fail before creating any directory

    git = git_state()
    _check_git(git, config.reproducibility.allow_dirty_git)
    chash = config_hash(config)
    sweep_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}-{chash[:8]}"
    fingerprint = environment_fingerprint()

    results = []
    for seed in config.reproducibility.seeds:
        run_dir = config.runs_dir / config.name / sweep_id / f"seed_{seed}"
        run_dir.mkdir(parents=True)
        run_config = config.model_copy(
            update={"reproducibility": config.reproducibility.model_copy(update={"seeds": (seed,)})}
        )
        save_config(run_config, run_dir / "config.yaml")
        _write_json(run_dir / "env.json", fingerprint)
        if git.dirty and git.diff:
            (run_dir / "git_diff.patch").write_text(git.diff)
        run_info = {
            "run_id": f"{sweep_id}-s{seed}",
            "sweep_id": sweep_id,
            "seed": seed,
            "experiment": config.experiment,
            "config_hash": chash,
            "git": git.to_dict(),
        }
        results.append(_execute(run_config, seed, run_dir, run_info, git, resumed=False))
    return results


def load_run_config(run_dir: Path) -> tuple[ExperimentConfig, dict[str, Any]]:
    with (run_dir / "config.yaml").open() as fh:
        config = ExperimentConfig.model_validate(yaml.safe_load(fh))
    run_info: dict[str, Any] = json.loads((run_dir / "run.json").read_text())
    return config, run_info


def resume_run(run_dir: Path) -> RunResult:
    """Continue an interrupted run in place; the experiment resumes from its latest checkpoint.

    Refuses if the code version differs from the one that started the run (unless the run
    was configured with allow_dirty_git), because the continuation would mix two programs.
    """
    config, run_info = load_run_config(run_dir)
    if run_info.get("status") == "completed":
        raise ProvenanceError(f"{run_dir} already completed")
    git = git_state()
    if not config.reproducibility.allow_dirty_git:
        _check_git(git, allow_dirty=False)
        if git.commit != run_info["git"]["commit"]:
            raise ProvenanceError(
                f"run started at commit {run_info['git']['commit']}, current is {git.commit}"
            )
    return _execute(config, run_info["seed"], run_dir, run_info, git, resumed=True)


def reproduce_run(run_dir: Path, runs_dir: Path | None = None) -> list[RunResult]:
    """Re-run a finished run from its stored config and seed, as a new sweep."""
    config, _ = load_run_config(run_dir)
    if runs_dir is not None:
        config = config.model_copy(update={"runs_dir": runs_dir})
    return run_experiment(config)
