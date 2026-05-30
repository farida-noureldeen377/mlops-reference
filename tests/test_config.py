from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.utils.config import TrainConfig, load_train_config
from src.utils.errors import ConfigError


def _base_cfg() -> dict:
    return {
        "seed": 42,
        "n_rows": 1000,
        "test_size": 0.2,
        "output_dir": "models",
        "model": {"C": 1.0, "max_iter": 1000},
    }


def _write_yaml(tmp_path: Path, cfg: dict) -> Path:
    p = tmp_path / "train.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def test_valid_yaml_loads_into_train_config(tmp_path: Path) -> None:
    cfg_path = _write_yaml(tmp_path, _base_cfg())
    cfg = load_train_config(cfg_path)
    assert isinstance(cfg, TrainConfig)
    assert cfg.seed == 42
    assert cfg.n_rows == 1000
    assert cfg.test_size == 0.2
    assert cfg.output_dir == "models"
    assert cfg.model.C == 1.0
    assert cfg.model.max_iter == 1000


def test_missing_required_key_raises_config_error(tmp_path: Path) -> None:
    cfg = _base_cfg()
    cfg.pop("seed")
    cfg_path = _write_yaml(tmp_path, cfg)
    with pytest.raises(ConfigError):
        load_train_config(cfg_path)


def test_unknown_extra_key_raises_config_error(tmp_path: Path) -> None:
    cfg = _base_cfg()
    cfg["unexpected_field"] = "boom"
    cfg_path = _write_yaml(tmp_path, cfg)
    with pytest.raises(ConfigError):
        load_train_config(cfg_path)


def test_invalid_type_raises_config_error(tmp_path: Path) -> None:
    cfg = _base_cfg()
    cfg["test_size"] = "not-a-float"
    cfg_path = _write_yaml(tmp_path, cfg)
    with pytest.raises(ConfigError):
        load_train_config(cfg_path)
