"""Experiment interface, run context, and registry.

An experiment is a class with a ``Params`` schema and a ``run(ctx)`` method. The runner owns
everything around it (seeding, provenance, tracking, run directory, status); the experiment
owns only the scientific procedure.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import torch

from synapse.core.checkpoint import CheckpointManager
from synapse.core.config import ExperimentConfig, StrictModel
from synapse.core.tracking import Tracker


@dataclass
class RunContext:
    config: ExperimentConfig
    params: StrictModel
    seed: int
    run_id: str
    run_dir: Path
    config_hash: str
    git_commit: str | None
    device: torch.device
    dtype: torch.dtype
    tracker: Tracker
    checkpoints: CheckpointManager
    logger: logging.Logger
    resumed: bool = False

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        self.tracker.log_metrics(metrics, step)

    def save_checkpoint(self, model: torch.nn.Module, step: int, **kwargs: Any) -> str:
        parent = self.checkpoints.latest()
        manifest = self.checkpoints.save(
            model,
            step=step,
            parent_id=parent.id if parent else None,
            config_hash=self.config_hash,
            git_commit=self.git_commit,
            **kwargs,
        )
        return manifest.id


class Experiment(ABC):
    Params: ClassVar[type[StrictModel]]

    @abstractmethod
    def run(self, ctx: RunContext) -> dict[str, Any]:
        """Execute the experiment and return a JSON-serialisable summary."""


_REGISTRY: dict[str, type[Experiment]] = {}


def register_experiment[E: type[Experiment]](name: str) -> Any:
    def decorator(cls: E) -> E:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"experiment {name!r} already registered")
        _REGISTRY[name] = cls
        return cls

    return decorator


# Modules whose import registers built-in experiments. Imported on demand by the runner, so
# importing synapse.experiments.base never pulls in model code.
BUILTIN_MODULES = (
    "synapse.experiments.smoke",
    "synapse.experiments.multitask",
    "synapse.experiments.sequential",
    "synapse.experiments.collect",
    "synapse.experiments.fm_probe",
    "synapse.experiments.fm_adapt",
    "synapse.experiments.controlled",
)


def get_experiment(name: str) -> type[Experiment]:
    import importlib

    for module in BUILTIN_MODULES:
        importlib.import_module(module)
    if name not in _REGISTRY:
        raise KeyError(f"unknown experiment {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]
