from __future__ import annotations

import argparse
import hashlib
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.generate import generate_dataset
from src.data.split import train_test_split_leak_safe
from src.training.artifact import update_latest_pointer, write_artifact
from src.utils.config import canonical_config_text, load_train_config
from src.utils.logging import get_logger

_logger = get_logger(__name__)


def _build_model_card(
    *,
    n_train: int,
    n_test: int,
    accuracy: float,
    f1: float,
    timestamp: str,
    config_hash: str,
    version: str,
) -> str:
    return (
        "# Model Card\n"
        "\n"
        "## Dataset\n"
        "Synthetic dataset of 1000 rows with 5 numeric features (f0..f4) and a\n"
        "binary `target`. Generated deterministically from a seeded NumPy RNG.\n"
        "\n"
        "## Model\n"
        "sklearn `Pipeline` with `StandardScaler` followed by `LogisticRegression`.\n"
        "Trained on the training split only; preprocessing is fit inside the pipeline\n"
        "to prevent leakage.\n"
        "\n"
        "## Metrics\n"
        "\n"
        "| metric | value |\n"
        "| --- | --- |\n"
        f"| accuracy | {accuracy:.6f} |\n"
        f"| f1 | {f1:.6f} |\n"
        f"| n_train | {n_train} |\n"
        f"| n_test | {n_test} |\n"
        "\n"
        "## Training\n"
        f"- timestamp (UTC): {timestamp}\n"
        f"- config_hash: {config_hash}\n"
        f"- version: {version}\n"
        "\n"
        "## Intended use\n"
        "Reference artifact for an MLOps pipeline. Not for production decisions.\n"
        "\n"
        "## Limitations\n"
        "Trained on synthetic data; predictions are not meaningful on real-world\n"
        "inputs and the model carries no domain validity.\n"
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the reference MLOps model.")
    parser.add_argument(
        "--config",
        default="configs/train.yaml",
        help="Path to the training YAML config.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config_path = Path(args.config)

    _logger.info(
        "training_started",
        extra={"event": "training_started", "config_path": str(config_path)},
    )

    cfg = load_train_config(config_path)
    # Fingerprint only the settings that determine the model — deliberately
    # excluding output_dir, which is a storage location, not a model input.
    import json as _json
    hash_payload = _json.dumps(
        {
            "seed": cfg.seed,
            "n_rows": cfg.n_rows,
            "test_size": cfg.test_size,
            "model": {"C": cfg.model.C, "max_iter": cfg.model.max_iter},
        },
        sort_keys=True,
    )
    config_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    _logger.info(
        "config_loaded",
        extra={
            "event": "config_loaded",
            "config_hash": config_hash,
            "seed": cfg.seed,
        },
    )

    df = generate_dataset(cfg.n_rows, cfg.seed)
    X_train, X_test, y_train, y_test = train_test_split_leak_safe(
        df, cfg.test_size, cfg.seed
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=cfg.model.C,
                    max_iter=cfg.model.max_iter,
                    random_state=cfg.seed,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    _logger.info(
        "model_fit",
        extra={"event": "model_fit", "n_train": int(len(X_train))},
    )

    preds = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))

    version = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    timestamp = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    metrics = {
        "accuracy": accuracy,
        "f1": f1,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "config_hash": config_hash,
        "version": version,
    }

    model_card = _build_model_card(
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        accuracy=accuracy,
        f1=f1,
        timestamp=timestamp,
        config_hash=config_hash,
        version=version,
    )

    models_root = Path(cfg.output_dir)
    artifact_dir = write_artifact(
        models_root=models_root,
        version=version,
        model=pipeline,
        metrics=metrics,
        model_card=model_card,
        reference_df=X_train,
    )
    update_latest_pointer(models_root, version)

    _logger.info(
        "training_complete",
        extra={
            "event": "training_complete",
            "version": version,
            "artifact_dir": str(artifact_dir),
            "accuracy": accuracy,
            "f1": f1,
            "config_hash": config_hash,
        },
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
