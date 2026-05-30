from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger

_logger = get_logger(__name__)

FEATURE_COLUMNS: list[str] = ["f0", "f1", "f2", "f3", "f4"]


def save_reference_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[FEATURE_COLUMNS].to_csv(path, index=False)
    size_bytes = path.stat().st_size
    _logger.info(
        "reference_data_saved",
        extra={"path": str(path), "size_bytes": size_bytes, "n_rows": int(len(df))},
    )


def load_reference_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Reference data not found at {path}")
    df = pd.read_csv(path)
    _logger.info(
        "reference_data_loaded",
        extra={"path": str(path), "n_rows": int(len(df))},
    )
    return df
