from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from src.monitoring.drift import drift_report
from src.utils.config import load_monitoring_config
from src.utils.logging import configure_logging, get_logger


def main() -> int:
    configure_logging()
    logger = get_logger(__name__)

    parser = argparse.ArgumentParser(prog="src.monitoring")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/monitoring.yaml")
    )
    args = parser.parse_args()

    cfg = load_monitoring_config(args.config)
    logger.info(
        "monitoring_start",
        extra={
            "reference": str(args.reference),
            "live": str(args.live),
            "psi_threshold": cfg.psi_threshold,
            "n_bins": cfg.n_bins,
        },
    )

    reference = pd.read_csv(args.reference)
    live = pd.read_csv(args.live)

    report = drift_report(
        reference=reference,
        live=live,
        threshold=cfg.psi_threshold,
        n_bins=cfg.n_bins,
    )

    sys.stdout.write(json.dumps(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
