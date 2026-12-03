"""Experiment tracking.

The run directory is the ground truth: ``params.json`` and ``metrics.jsonl`` are plain files
readable without any tracking server. MLflow mirrors the same data for browsing/comparison
and can be disabled without changing what is recorded on disk.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Protocol


class Tracker(Protocol):
    def log_params(self, params: dict[str, Any]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], step: int) -> None: ...
    def log_artifact(self, path: Path) -> None: ...
    def set_tags(self, tags: dict[str, str]) -> None: ...
    def close(self, status: str) -> None: ...


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        full = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{full}."))
        else:
            out[full] = value
    return out


class NullTracker:
    def log_params(self, params: dict[str, Any]) -> None:
        pass

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        pass

    def log_artifact(self, path: Path) -> None:
        pass

    def set_tags(self, tags: dict[str, str]) -> None:
        pass

    def close(self, status: str) -> None:
        pass


class JsonlTracker:
    """Appends one JSON object per ``log_metrics`` call to ``metrics.jsonl``."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.metrics_path = run_dir / "metrics.jsonl"
        self._fh = self.metrics_path.open("a")

    def log_params(self, params: dict[str, Any]) -> None:
        (self.run_dir / "params.json").write_text(json.dumps(params, indent=2, default=str))

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        for k, v in metrics.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise TypeError(f"metric {k!r} must be numeric, got {type(v).__name__}")
        record = {"step": step, "time": time.time(), **{k: float(v) for k, v in metrics.items()}}
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def log_artifact(self, path: Path) -> None:
        pass  # artifacts already live in the run directory

    def set_tags(self, tags: dict[str, str]) -> None:
        tag_path = self.run_dir / "tags.json"
        existing = json.loads(tag_path.read_text()) if tag_path.exists() else {}
        existing.update(tags)
        tag_path.write_text(json.dumps(existing, indent=2))

    def close(self, status: str) -> None:
        self._fh.close()


class MlflowTracker:
    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str,
        run_name: str,
        artifact_root: Path,
        tags: dict[str, str] | None = None,
    ) -> None:
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow  # imported lazily: slow import, optional at runtime

        self._mlflow = mlflow
        self._client = mlflow.MlflowClient(tracking_uri=tracking_uri)
        exp = self._client.get_experiment_by_name(experiment_name)
        if exp is None:
            artifact_root.mkdir(parents=True, exist_ok=True)
            exp_id = self._client.create_experiment(
                experiment_name, artifact_location=artifact_root.resolve().as_uri()
            )
        else:
            exp_id = exp.experiment_id
        run = self._client.create_run(exp_id, run_name=run_name, tags=tags or {})
        self.run_id: str = run.info.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        for key, value in flatten(params).items():
            self._client.log_param(self.run_id, key, json.dumps(value, default=str)[:6000])

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        ts = int(time.time() * 1000)
        for key, value in metrics.items():
            if math.isfinite(float(value)):
                self._client.log_metric(self.run_id, key, float(value), timestamp=ts, step=step)

    def log_artifact(self, path: Path) -> None:
        self._client.log_artifact(self.run_id, str(path))

    def set_tags(self, tags: dict[str, str]) -> None:
        for key, value in tags.items():
            self._client.set_tag(self.run_id, key, value)

    def close(self, status: str) -> None:
        mapping = {"completed": "FINISHED", "failed": "FAILED", "interrupted": "KILLED"}
        self._client.set_terminated(self.run_id, status=mapping.get(status, "FINISHED"))


class CompositeTracker:
    def __init__(self, trackers: list[Tracker]) -> None:
        self.trackers = trackers

    def log_params(self, params: dict[str, Any]) -> None:
        for t in self.trackers:
            t.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        for t in self.trackers:
            t.log_metrics(metrics, step)

    def log_artifact(self, path: Path) -> None:
        for t in self.trackers:
            t.log_artifact(path)

    def set_tags(self, tags: dict[str, str]) -> None:
        for t in self.trackers:
            t.set_tags(tags)

    def close(self, status: str) -> None:
        for t in self.trackers:
            t.close(status)
