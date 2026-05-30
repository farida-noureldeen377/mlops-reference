from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.logging import get_logger

_logger = get_logger(__name__)


def train_test_split_leak_safe(
    df: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split returns raw DataFrames; preprocessing must happen INSIDE a sklearn Pipeline fit on X_train ONLY."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")

    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    _logger.info(
        "split_complete",
        extra={
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "test_size": test_size,
            "seed": seed,
        },
    )
    return X_train, X_test, y_train, y_test
