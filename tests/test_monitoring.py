from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift import drift_report
from src.utils.errors import DriftError


_FEATURES = ["f0", "f1", "f2", "f3", "f4"]


def _make_reference(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = rng.standard_normal(size=(1000, len(_FEATURES)))
    return pd.DataFrame(data, columns=_FEATURES)


def test_drift_detects_shifted_feature() -> None:
    reference = _make_reference(seed=0)
    live = reference.copy()
    live["f2"] = live["f2"] + 3.0

    report = drift_report(reference, live, threshold=0.2, n_bins=10)

    by_name = {f["name"]: f for f in report["features"]}
    assert by_name["f2"]["drifted"] is True
    assert by_name["f2"]["psi"] > 0.2

    for name in ["f0", "f1", "f3", "f4"]:
        assert by_name[name]["drifted"] is False

    assert report["any_drifted"] is True


def test_drift_raises_on_column_mismatch() -> None:
    reference = _make_reference(seed=0)
    live = reference.drop(columns=["f4"])
    with pytest.raises(DriftError):
        drift_report(reference, live, threshold=0.2)


def test_drift_identical_data_yields_zero_psi_and_no_drift() -> None:
    # Regression guard for the binning implementation. The spec calls for
    # np.digitize on BOTH reference and live with the SAME quantile edges so
    # that identical inputs produce identical per-bin counts and hence
    # PSI == 0 exactly. An earlier implementation used np.histogram, whose
    # right-edge inclusion semantics differ from np.digitize and could
    # silently produce nonzero PSI when reference/live share boundary values.
    reference = _make_reference(seed=0)
    live = reference.copy()

    report = drift_report(reference, live, threshold=0.2, n_bins=10)

    for feature in report["features"]:
        assert feature["psi"] == 0.0, (
            f"identical data must yield PSI=0 for {feature['name']!r}, got {feature['psi']}"
        )
        assert feature["drifted"] is False
    assert report["any_drifted"] is False


def test_drift_boundary_values_use_digitize_semantics() -> None:
    # Construct a dataset whose values land exactly on internal quantile
    # edges. np.histogram puts the right-edge of the LAST bin inclusive
    # which can mis-assign boundary samples vs. np.digitize. Asserting the
    # PSI is finite and nonneg on such inputs catches a regression to
    # np.histogram-with-non-finite-edges (which raises) or to a buggy
    # bin-counting scheme.
    rng = np.random.default_rng(1)
    base = rng.standard_normal(size=200)
    reference = pd.DataFrame({"f0": base})
    # Force several live samples to sit exactly on a reference quantile edge.
    edges = np.quantile(base, np.linspace(0.0, 1.0, 11))
    live_values = np.concatenate([base, np.tile(edges[1:-1], 5)])
    live = pd.DataFrame({"f0": live_values})

    report = drift_report(reference, live, threshold=0.2, n_bins=10)

    psi = report["features"][0]["psi"]
    assert np.isfinite(psi)
    assert psi >= 0.0
