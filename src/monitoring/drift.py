from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd

from src.utils.errors import DriftError
from src.utils.logging import get_logger

_logger = get_logger(__name__)


class FeatureDrift(TypedDict):
    name: str
    psi: float
    drifted: bool


class DriftReport(TypedDict):
    features: list[FeatureDrift]
    any_drifted: bool


def drift_report(
    reference: pd.DataFrame,
    live: pd.DataFrame,
    threshold: float,
    n_bins: int = 10,
) -> DriftReport:
    ref_cols = set(reference.columns)
    live_cols = set(live.columns)
    if ref_cols != live_cols:
        missing_in_live = sorted(ref_cols - live_cols)
        missing_in_ref = sorted(live_cols - ref_cols)
        raise DriftError(
            f"Column mismatch between reference and live: "
            f"missing_in_live={missing_in_live}, missing_in_ref={missing_in_ref}"
        )

    eps = 1e-6
    features: list[FeatureDrift] = []
    for col in reference.columns:
        edges = np.quantile(
            reference[col].to_numpy(), np.linspace(0.0, 1.0, n_bins + 1)
        )
        edges[0] = -np.inf
        edges[-1] = np.inf

        # Spec: apply np.digitize to BOTH reference and live with these edges,
        # then collapse to per-bin counts. np.digitize with right=False returns
        # indices in [1, n_bins] given our -inf/+inf sentinels at edges[0] and
        # edges[-1].
        ref_idx = np.digitize(reference[col].to_numpy(), edges, right=False)
        live_idx = np.digitize(live[col].to_numpy(), edges, right=False)
        ref_counts = np.bincount(ref_idx, minlength=n_bins + 2)[1 : n_bins + 1].astype(
            float
        )
        live_counts = np.bincount(live_idx, minlength=n_bins + 2)[
            1 : n_bins + 1
        ].astype(float)

        p_ref = (ref_counts + eps) / (ref_counts.sum() + eps * n_bins)
        p_live = (live_counts + eps) / (live_counts.sum() + eps * n_bins)

        psi = float(np.sum((p_live - p_ref) * np.log(p_live / p_ref)))
        drifted = bool(psi > threshold)

        feature: FeatureDrift = {"name": str(col), "psi": psi, "drifted": drifted}
        features.append(feature)
        _logger.info(
            "drift_feature",
            extra={"feature": str(col), "psi": psi, "drifted": drifted},
        )

    any_drifted = any(f["drifted"] for f in features)
    return {"features": features, "any_drifted": any_drifted}
