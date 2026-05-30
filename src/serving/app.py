from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, Request, Response

from src.serving.model_loader import ModelLoader
from src.serving.schemas import HealthResponse, PredictRequest, PredictResponse
from src.utils.config import load_serving_config
from src.utils.logging import configure_logging, get_logger


def create_app(config_path: str | Path = "configs/serving.yaml") -> FastAPI:
    configure_logging()
    cfg = load_serving_config(Path(config_path))

    loader = ModelLoader(Path(cfg.model_dir))
    loader.load()

    access_logger = get_logger("serving.access")
    app = FastAPI()
    app.state.loader = loader

    @app.middleware("http")
    async def access_log_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        status_code = 500
        try:
            response: Response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            latency_ms = (time.perf_counter() - start) * 1000.0
            access_logger.info(
                "request",
                extra={
                    "event": "request",
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "latency_ms": round(latency_ms, 3),
                },
            )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", model_version=loader.version)

    @app.post("/predict", response_model=PredictResponse)
    async def predict(req: PredictRequest) -> PredictResponse:
        return loader.predict(req)

    return app
