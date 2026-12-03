"""Typed experiment configuration.

Configs are YAML files validated by pydantic models with ``extra="forbid"``: an unknown or
misspelled key is an error, never silently ignored. Experiment-specific settings live under
``params`` and are validated by the experiment's own ``Params`` schema (see
:mod:`synapse.experiments.base`).

Precedence: YAML file, then ``--set dotted.key=value`` overrides (values parsed as YAML).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    """Base for all config schemas: immutable, rejects unknown keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DeviceConfig(StrictModel):
    device: Literal["auto", "cuda", "cpu"] = "auto"
    # fp32 is the default on purpose: on the GTX 1650 (TU117, no tensor cores) fp16 GEMM was
    # measured ~4x slower than fp32. See PLAN_PHASE0_1.md section 1.
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"


class ReproducibilityConfig(StrictModel):
    seeds: tuple[int, ...] = (42, 123, 456)
    deterministic: bool = True
    # Refuse to run from a git tree with uncommitted changes unless explicitly allowed.
    # When allowed, the diff is stored in the run directory.
    allow_dirty_git: bool = False

    @field_validator("seeds")
    @classmethod
    def _seeds_valid(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v:
            raise ValueError("at least one seed is required")
        if len(set(v)) != len(v):
            raise ValueError(f"duplicate seeds: {v}")
        if any(s < 0 for s in v):
            raise ValueError("seeds must be non-negative")
        return v


class TrackingConfig(StrictModel):
    mlflow: bool = True
    mlflow_uri: str = "sqlite:///mlruns.db"


class CheckpointConfig(StrictModel):
    every_n_steps: int | None = Field(default=None, gt=0)
    keep_last: int | None = Field(default=3, gt=0)


class ExperimentConfig(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    experiment: str  # key in the experiment registry
    description: str = ""
    runs_dir: Path = Path("runs")
    device: DeviceConfig = DeviceConfig()
    reproducibility: ReproducibilityConfig = ReproducibilityConfig()
    tracking: TrackingConfig = TrackingConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    params: dict[str, Any] = Field(default_factory=dict)


class ConfigError(ValueError):
    pass


def parse_override(override: str) -> tuple[list[str], Any]:
    """Parse ``a.b.c=value``; the value is parsed as YAML (``3`` -> int, ``[1,2]`` -> list)."""
    if "=" not in override:
        raise ConfigError(f"override must look like key=value, got {override!r}")
    key, raw = override.split("=", 1)
    parts = key.strip().split(".")
    if not all(parts):
        raise ConfigError(f"invalid override key {key!r}")
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        # PyYAML implements YAML 1.1, which reads "1e-3" (no dot) as a string.
        with contextlib.suppress(ValueError):
            value = float(value)
    return parts, value


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Return a copy of ``data`` with dotted overrides applied."""
    result: dict[str, Any] = json.loads(json.dumps(data, default=str))
    for item in overrides:
        parts, value = parse_override(item)
        node = result
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ConfigError(f"cannot set {item!r}: {part!r} is not a mapping")
            node = child
        node[parts[-1]] = value
    return result


def load_config(path: Path | str, overrides: list[str] | None = None) -> ExperimentConfig:
    with Path(path).open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    data = apply_overrides(data, overrides or [])
    return ExperimentConfig.model_validate(data)


def save_config(config: ExperimentConfig, path: Path) -> None:
    with path.open("w") as fh:
        yaml.safe_dump(config.model_dump(mode="json"), fh, sort_keys=False)


def canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: ExperimentConfig) -> str:
    """Content hash identifying what an experiment computes.

    Excludes fields that do not change the computation of a single run: the seed list
    (each run records its own seed), the free-text description, and ``runs_dir``.
    """
    data = config.model_dump(mode="json")
    data["reproducibility"].pop("seeds")
    data.pop("description")
    data.pop("runs_dir")
    return hashlib.sha256(canonical_json(data).encode()).hexdigest()


def validate_params[P: BaseModel](schema: type[P], params: dict[str, Any]) -> P:
    return schema.model_validate(params)
