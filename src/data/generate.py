from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logging import get_logger

_logger = get_logger(__name__)

_FEATURE_NAMES = ["f0", "f1", "f2", "f3", "f4"]
_MAX_ATTEMPTS = 5


def generate_dataset(n_rows: int, seed: int) -> pd.DataFrame:
    if n_rows <= 0:
        raise ValueError(f"n_rows must be > 0, got {n_rows}")

    for attempt in range(_MAX_ATTEMPTS):
        rng = np.random.default_rng(seed + attempt)
        features = rng.standard_normal(size=(n_rows, len(_FEATURE_NAMES)))
        f0, f1, f2, f3, f4 = features.T
        logits = 0.7 * f0 - 0.5 * f1 + 0.3 * f2 + 0.1 * f3 - 0.2 * f4
        prob = 1.0 / (1.0 + np.exp(-logits))
        target = (rng.random(n_rows) < prob).astype(int)

        if np.unique(target).size == 2:
            df = pd.DataFrame(features, columns=_FEATURE_NAMES)
            df["target"] = target
            _logger.info(
                "dataset_generated",
                extra={
                    "n_rows": n_rows,
                    "seed": seed,
                    "attempt": attempt,
                    "positive_rate": float(target.mean()),
                },
            )
            return df

    raise RuntimeError(
        f"generate_dataset failed to produce both classes after {_MAX_ATTEMPTS} attempts"
    )
