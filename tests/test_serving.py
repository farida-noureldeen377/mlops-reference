from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from src.serving.app import create_app


def _write_serving_yaml(tmp_path: Path, models_root: Path) -> Path:
    cfg = {
        "host": "0.0.0.0",
        "port": 8000,
        "model_dir": str(models_root),
    }
    yaml_path = tmp_path / "serving.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def test_health_endpoint(trained_artifact: dict, tmp_path: Path) -> None:
    serving_yaml = _write_serving_yaml(tmp_path, trained_artifact["models_root"])
    app = create_app(serving_yaml)
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_version"] == trained_artifact["version"]


def test_predict_valid_payload(trained_artifact: dict, tmp_path: Path) -> None:
    serving_yaml = _write_serving_yaml(tmp_path, trained_artifact["models_root"])
    app = create_app(serving_yaml)
    client = TestClient(app)

    payload = {"f0": 0.0, "f1": 0.0, "f2": 0.0, "f3": 0.0, "f4": 0.0}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"] == trained_artifact["version"]


def test_predict_missing_field_returns_422(
    trained_artifact: dict, tmp_path: Path
) -> None:
    serving_yaml = _write_serving_yaml(tmp_path, trained_artifact["models_root"])
    app = create_app(serving_yaml)
    client = TestClient(app)

    payload = {"f0": 0.0, "f1": 0.0, "f2": 0.0, "f3": 0.0}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
    assert resp.status_code != 500
    assert "f4" in resp.text
