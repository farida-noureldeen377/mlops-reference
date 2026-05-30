from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from src.serving.app import create_app
from src.utils.config import load_serving_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the serving API")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/serving.yaml"),
        help="Path to serving config YAML",
    )
    args = parser.parse_args()

    cfg = load_serving_config(args.config)
    app = create_app(args.config)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_config=None)


if __name__ == "__main__":
    main()
