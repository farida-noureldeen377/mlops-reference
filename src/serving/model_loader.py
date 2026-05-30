from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.serving.schemas import PredictRequest, PredictResponse
from src.training.artifact import (
    ARTIFACT_FILE_MODEL,
    read_latest_version,
)
from src.utils.errors import ArtifactNotFoundError
from src.utils.logging import get_logger

_logger = get_logger(__name__)


class ModelLoader:
    def __init__(self, models_root: Path) -> None:
        self._models_root: Path = Path(models_root)
        self._model: Any | None = None
        self._version: str | None = None

    def load(self) -> None:
        if not self._models_root.is_dir():
            raise ArtifactNotFoundError(
                f"Models root not found: {self._models_root}"
            )
        version = read_latest_version(self._models_root)
        model_path = self._models_root / version / ARTIFACT_FILE_MODEL
        if not model_path.is_file():
            raise ArtifactNotFoundError(
                f"Model file not found: {model_path}"
            )
        self._model = joblib.load(model_path)
        self._version = version
        _logger.info(
            "model_loaded",
            extra={
                "event": "model_loaded",
                "version": version,
                "model_path": str(model_path),
            },
        )

    @property
    def version(self) -> str:
        if self._version is None:
            raise ArtifactNotFoundError("Model has not been loaded")
        return self._version

    def predict(self, req: PredictRequest) -> PredictResponse:
        if self._model is None:
            raise ArtifactNotFoundError("Model has not been loaded")
        features = np.array([[req.f0, req.f1, req.f2, req.f3, req.f4]])
        proba = self._model.predict_proba(features)[0]
        pred = int(np.argmax(proba))
        return PredictResponse(
            prediction=pred,
            probability=float(proba[pred]),
            model_version=self.version,
        )
