from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.training.train import main as train_main


def _write_small_config(tmp_path: Path) -> Path:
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


def _read_metrics(models_root: Path) -> dict:
    version = (models_root / "latest.txt").read_text(encoding="utf-8").strip()
    metrics_path = models_root / version / "metrics.json"
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def test_training_is_deterministic_and_writes_artifacts(tmp_path: Path) -> None:
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()

    cfg_a = _write_small_config(run_a)
    cfg_b = _write_small_config(run_b)

    rc_a = train_main(["--config", str(cfg_a)])
    rc_b = train_main(["--config", str(cfg_b)])
    assert rc_a == 0
    assert rc_b == 0

    metrics_a = _read_metrics(run_a / "models")
    metrics_b = _read_metrics(run_b / "models")

    deterministic_keys = ["accuracy", "f1", "config_hash", "n_train", "n_test"]
    assert {k: metrics_a[k] for k in deterministic_keys} == {
        k: metrics_b[k] for k in deterministic_keys
    }

    models_root = run_a / "models"
    version = metrics_a["version"]
    artifact_dir = models_root / version
    assert (artifact_dir / "model.pkl").is_file()
    assert (artifact_dir / "metrics.json").is_file()
    assert (artifact_dir / "model_card.md").is_file()
    assert (artifact_dir / "reference.csv").is_file()

    latest_text = (models_root / "latest.txt").read_text(encoding="utf-8").strip()
    assert latest_text == version

    card = (artifact_dir / "model_card.md").read_text(encoding="utf-8")
    assert len(card.strip()) > 0
    # The spec mandates dataset, model, metrics, training datetime, intended
    # use AND limitations sections — earlier this test only checked half of
    # them, so a card missing "Intended use" or "Limitations" would have
    # passed silently.
    for header in [
        "# Model Card",
        "## Dataset",
        "## Model",
        "## Metrics",
        "## Training",
        "## Intended use",
        "## Limitations",
    ]:
        assert header in card, f"model_card.md missing required section {header!r}"
