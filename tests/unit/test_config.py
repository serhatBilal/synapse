from pathlib import Path

import pytest
from pydantic import ValidationError

from synapse.core.config import (
    ConfigError,
    ExperimentConfig,
    apply_overrides,
    config_hash,
    load_config,
    save_config,
)

BASE = {"name": "t", "experiment": "smoke_regression", "params": {"steps": 5}}


def test_unknown_key_rejected() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**BASE, "devcie": {"device": "cpu"}})
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**BASE, "device": {"devcie": "cpu"}})


def test_invalid_values_rejected() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**BASE, "device": {"precision": "fp8"}})
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**BASE, "reproducibility": {"seeds": [1, 1]}})
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**BASE, "reproducibility": {"seeds": []}})
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**BASE, "name": "has space"})


def test_overrides_are_typed() -> None:
    out = apply_overrides(
        BASE,
        ["params.steps=10", "params.lr=1e-3", "device.device=cpu", "reproducibility.seeds=[1, 2]"],
    )
    assert out["params"]["steps"] == 10
    assert out["params"]["lr"] == pytest.approx(1e-3)
    assert out["reproducibility"]["seeds"] == [1, 2]
    assert BASE["params"] == {"steps": 5}  # input untouched


def test_bad_override() -> None:
    with pytest.raises(ConfigError):
        apply_overrides(BASE, ["no_equals_sign"])
    with pytest.raises(ConfigError):
        apply_overrides(BASE, ["name.sub=1"])  # name is a string, not a mapping


def test_hash_stability_and_sensitivity() -> None:
    a = ExperimentConfig.model_validate(BASE)
    b = ExperimentConfig.model_validate(BASE)
    assert config_hash(a) == config_hash(b)
    changed = ExperimentConfig.model_validate(apply_overrides(BASE, ["params.steps=6"]))
    assert config_hash(changed) != config_hash(a)
    # seeds / description / runs_dir do not define what a single run computes
    same = ExperimentConfig.model_validate(
        apply_overrides(BASE, ["reproducibility.seeds=[7]", "description=x", "runs_dir=/tmp/x"])
    )
    assert config_hash(same) == config_hash(a)


def test_yaml_roundtrip(tmp_path: Path) -> None:
    cfg = ExperimentConfig.model_validate(BASE)
    save_config(cfg, tmp_path / "c.yaml")
    loaded = load_config(tmp_path / "c.yaml")
    assert loaded == cfg
    assert config_hash(loaded) == config_hash(cfg)


def test_repo_configs_validate() -> None:
    root = Path(__file__).resolve().parents[2]
    from synapse.experiments.base import get_experiment

    paths = list((root / "configs" / "exp").glob("*.yaml"))
    assert paths
    for path in paths:
        cfg = load_config(path)
        get_experiment(cfg.experiment).Params.model_validate(cfg.params)
