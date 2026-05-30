from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from src.utils.errors import ConfigError


class TrainModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    C: float
    max_iter: int


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int
    n_rows: int
    test_size: float
    output_dir: str
    model: TrainModelConfig


class ServingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str
    port: int
    model_dir: str


class MonitoringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    psi_threshold: float
    n_bins: int


def _read_yaml(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {p} must be a YAML mapping at the top level")
    return data


def load_train_config(path: str | Path) -> TrainConfig:
    data = _read_yaml(path)
    try:
        return TrainConfig(**data)
    except ValidationError as e:
        raise ConfigError(f"Invalid train config at {path}: {e}") from e


def load_serving_config(path: str | Path) -> ServingConfig:
    data = _read_yaml(path)
    try:
        return ServingConfig(**data)
    except ValidationError as e:
        raise ConfigError(f"Invalid serving config at {path}: {e}") from e


def load_monitoring_config(path: str | Path) -> MonitoringConfig:
    data = _read_yaml(path)
    try:
        return MonitoringConfig(**data)
    except ValidationError as e:
        raise ConfigError(f"Invalid monitoring config at {path}: {e}") from e


def canonical_config_text(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    return p.read_text(encoding="utf-8")
