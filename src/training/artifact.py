from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data.reference import save_reference_data
from src.utils.errors import ArtifactNotFoundError
from src.utils.logging import get_logger

ARTIFACT_FILE_MODEL = "model.pkl"
ARTIFACT_FILE_METRICS = "metrics.json"
ARTIFACT_FILE_CARD = "model_card.md"
ARTIFACT_FILE_REFERENCE = "reference.csv"
LATEST_POINTER = "latest.txt"

_logger = get_logger(__name__)


def write_artifact(
    models_root: Path,
    version: str,
    model: Any,
    metrics: dict,
    model_card: str,
    reference_df: pd.DataFrame,
) -> Path:
    artifact_dir = models_root / version
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifact_dir / ARTIFACT_FILE_MODEL
    joblib.dump(model, model_path)

    metrics_path = artifact_dir / ARTIFACT_FILE_METRICS
    metrics_path.write_text(
        json.dumps(metrics, sort_keys=True, indent=2), encoding="utf-8"
    )

    card_path = artifact_dir / ARTIFACT_FILE_CARD
    card_path.write_text(model_card, encoding="utf-8")

    reference_path = artifact_dir / ARTIFACT_FILE_REFERENCE
    save_reference_data(reference_df, reference_path)

    _logger.info(
        "artifact_written",
        extra={
            "event": "artifact_written",
            "version": version,
            "artifact_dir": str(artifact_dir),
        },
    )
    return artifact_dir


def update_latest_pointer(models_root: Path, version: str) -> None:
    models_root.mkdir(parents=True, exist_ok=True)
    pointer = models_root / LATEST_POINTER
    pointer.write_text(version, encoding="utf-8")
    _logger.info(
        "latest_pointer_updated",
        extra={
            "event": "latest_pointer_updated",
            "version": version,
            "pointer": str(pointer),
        },
    )


def read_latest_version(models_root: Path) -> str:
    pointer = models_root / LATEST_POINTER
    if not pointer.exists():
        raise ArtifactNotFoundError(f"Latest pointer not found at {pointer}")
    version = pointer.read_text(encoding="utf-8").strip()
    if not version:
        raise ArtifactNotFoundError(f"Latest pointer at {pointer} is empty")
    return version


def resolve_artifact_dir(models_root: Path, version: str | None = None) -> Path:
    resolved_version = version if version is not None else read_latest_version(models_root)
    artifact_dir = models_root / resolved_version
    if not artifact_dir.is_dir():
        raise ArtifactNotFoundError(f"Artifact directory not found: {artifact_dir}")
    return artifact_dir
