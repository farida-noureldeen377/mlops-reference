from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    f0: float
    f1: float
    f2: float
    f3: float
    f4: float


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
