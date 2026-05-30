# mlops-reference

A reference repository that wraps a small scikit-learn classifier in the full
production envelope. The infrastructure — reproducible training, structured
logging, typed configs, a serving API, drift monitoring, multi-stage Docker,
and an ordered CI pipeline — is the deliverable, not the model.

## What it does

Given a synthetic tabular dataset, the system:

- **Trains** a leak-safe scikit-learn pipeline (StandardScaler + LogisticRegression).
- **Versions** each run into a timestamped artifact directory with a `latest.txt` pointer.
- **Serves** predictions over a FastAPI app (`POST /predict`, `GET /health`).
- **Monitors** for data drift using a PSI report against the training distribution.

Reproducibility is enforced: the same config produces identical metrics and the
same model fingerprint, independent of where artifacts are saved.

## How it's organized

| Layer | Responsibility |
|-------|----------------|
| `configs/` | All tunables as YAML (no magic numbers in code) |
| `src/utils/` | Typed config loading, structured JSON logging, error types |
| `src/data/` | Synthetic data generation + leak-safe train/test split |
| `src/training/` | Training entrypoint + versioned artifact registry |
| `src/serving/` | FastAPI app, request schemas, runtime model loader |
| `src/monitoring/` | PSI-based drift detection |
| `tests/` | Test suite covering training, serving, monitoring, config |
| `docker/` | Multi-stage Dockerfile + docker-compose |
| `.github/workflows/` | CI: lint → typecheck → test → build → integration |

## Requirements

- Python 3.11
- Dependencies are pinned in `pyproject.toml`

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Common commands

```bash
make test       # run the test suite
make train      # train a model into models/<version>/
make serve      # start the FastAPI app on :8000
make lint       # ruff lint + format check
make typecheck  # mypy
```

## Versioning

Each training run writes `models/<UTC_TIMESTAMP>/` and updates `models/latest.txt`.
`metrics.json` contains only deterministic fields (accuracy, f1, config_hash,
n_train, n_test, version); the human-readable training datetime lives in
`model_card.md`. The `config_hash` fingerprints the model-determining settings
(seed, dataset size, split ratio, model hyperparameters) and deliberately
excludes the output directory.

## Drift monitoring

`drift_report` uses Population Stability Index with quantile bins derived from
the reference (training) distribution. The threshold is set in
`configs/monitoring.yaml`.

## Deliberately omitted

No MLflow server, Weights & Biases, Airflow, or Kubeflow. The registry is the
timestamped `models/` directory plus a `latest.txt` pointer, keeping the repo
runnable end-to-end without external accounts.
