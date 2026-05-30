from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


@pytest.fixture
def small_train_yaml(tmp_path: Path) -> Path:
    cfg = {
        "seed": 42,
        "n_rows": 200,
        "test_size": 0.25,
        "output_dir": str(tmp_path / "models"),
        "model": {"C": 1.0, "max_iter": 200},
    }
    yaml_path = tmp_path / "train.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


@pytest.fixture
def trained_artifact(
    small_train_yaml: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    from src.training.train import main as train_main

    rc = train_main(["--config", str(small_train_yaml)])
    assert rc == 0

    models_root = tmp_path / "models"
    latest_path = models_root / "latest.txt"
    version = latest_path.read_text(encoding="utf-8").strip()
    artifact_dir = models_root / version
    metrics = json.loads((artifact_dir / "metrics.json").read_text(encoding="utf-8"))

    return {
        "models_root": models_root,
        "version": version,
        "metrics": metrics,
        "artifact_dir": artifact_dir,
    }
