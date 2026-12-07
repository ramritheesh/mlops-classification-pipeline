# End-to-End MLOps Classification Pipeline

An end-to-end machine learning engineering pipeline demonstrating schema validation, leakage-safe preprocessing, 5-fold Stratified Cross-Validation champion selection, MLflow experiment tracking and SQLite Model Registry (`sqlite:///mlruns.db`), decoupled FastAPI serving with Pydantic v2 validation, privacy-preserving JSONL prediction logging, Docker containerization, and GitHub Actions CI.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![MLflow](https://img.shields.io/badge/MLflow-2.17-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-38%20Passed-10B981)](tests/)
[![Ruff](https://img.shields.io/badge/Code%20Style-Ruff-111111)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Medical & Educational Disclaimer:** This project uses the scikit-learn Breast Cancer Wisconsin (Diagnostic) benchmark dataset (`N=569`) solely to demonstrate MLOps engineering practices. **It is not a clinical diagnostic tool and must never be used for medical diagnosis or healthcare decisions.**

---

## Problem Formulation & Dataset

- **Dataset:** `sklearn.datasets.load_breast_cancer()` (Breast Cancer Wisconsin Diagnostic benchmark, distributed via scikit-learn under BSD-3-Clause).
- **Samples & Features:** `569` instances (`212` Malignant, `357` Benign) and `30` continuous numeric cell-nucleus features.
- **Class Convention:** `0` = **Malignant** (primary positive class for clinical sensitivity/recall), `1` = **Benign**.
- **Split & Leakage Prevention (`src/data.py`, `src/validation.py`, `src/preprocessing.py`):**
  - Stratified 80/20 split (`random_state=42`): `455` training samples / `114` test samples, verified `0` index overlap via `validate_split()`.
  - `StandardScaler` is encapsulated inside a scikit-learn `Pipeline` (`build_pipeline()`) so scaling statistics are computed strictly on training folds.

---

## Architecture Overview

```mermaid
flowchart TD
    Data["Breast Cancer Benchmark (N=569, 30 features)"] --> Validate["Schema & Bounds Validation (src/validation.py)"]
    Validate --> Split["Stratified 80/20 Split (Train=455, Test=114, 0 Overlap)"]
    Split --> CV["5-Fold Stratified CV: Logistic Regression vs Random Forest"]
    CV --> Select["Champion Selection (Primary: cv_mean_f1_malignant)"]
    Select --> MLflow[("MLflow Tracking & Registry: sqlite:///mlruns.db")]
    Select --> Export["Export models/model.joblib + models/metadata.json"]
    Export --> API["FastAPI Service (app/main.py) + Pydantic v2 (extra=forbid)"]
    API --> Mon["Privacy-Preserving JSONL Logs (logs/prediction_logs.jsonl)"]
```

---

## Training, Selection & Evaluation Results

Candidate algorithms are compared using 5-fold Stratified Cross-Validation on the training split (`N=455`). The champion is selected by highest `cv_mean_f1_malignant` (`pos_label=0`), breaking ties on `cv_mean_recall_malignant`.

### 5-Fold Stratified CV on Training Set (`N=455`)

| Candidate Algorithm | Mean CV F1 (Malignant) | Mean CV Recall (Malignant) | Mean CV Accuracy | Mean CV ROC-AUC | Status |
|---|---:|---:|---:|---:|---|
| **Logistic Regression (`C=1.0`, L2)** | **0.9703 (±0.0135)** | **0.9647** | **0.9780** | **0.9959** | **Champion (`breast-cancer-champion`)** |
| Random Forest (`100` trees, `max_depth=5`) | 0.9434 (±0.0255) | 0.9353 | 0.9582 | 0.9892 | Baseline Runner-Up |

*(Note: Random Forest CV ROC-AUC reflects minor `scikit-learn` version sensitivity—`0.9892` in the original `1.5.2` run vs. `0.9903` when re-run under `1.7.2`.)*

### Held-Out Test Set Evaluation (`N=114`)

| Metric | Logistic Regression (Champion) | Random Forest (Runner-Up) |
|---|---:|---:|
| Test Accuracy | **98.25%** | 95.61% |
| Test F1 (Malignant) | **0.9762** | 0.9398 |
| Test Recall (Malignant) | **97.62%** | 92.86% |
| Test Precision (Malignant) | **97.62%** | 95.12% |
| Test F1 (Macro) | **0.9812** | 0.9526 |
| Test ROC-AUC | **0.9954** | 0.9934 |

**Champion Confusion Matrix (`N=114`, Positive = Malignant `0`):** `TP = 41`, `FN = 1`, `FP = 1`, `TN = 71` (Benign specificity `98.61%`).

*(Champion Logistic Regression CV and test metrics are exported in `models/metadata.json`; Random Forest runner-up metrics come from `src/train.py` evaluation.)*

---

## Visual Verification (Local Service Screenshots)

### 1. MLflow Experiment Tracking & Model Registry
![MLflow Experiment Tracking](docs/screenshots/mlflow-experiments.png)
![MLflow Model Registry](docs/screenshots/mlflow-model-registry.png)

### 2. FastAPI Swagger UI & Inference Endpoints
![FastAPI Swagger UI](docs/screenshots/fastapi-swagger.png)
![Single Prediction](docs/screenshots/single-prediction.png)
![Batch Prediction](docs/screenshots/batch-prediction.png)

### 3. Local Prediction Monitoring Summary
![Monitoring Summary](docs/screenshots/monitoring-summary.png)

---

## Technology Stack & Project Structure

- **Core:** Python `3.11`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`
- **Tracking & Serving:** `mlflow` (SQLite backend + Model Registry), `sqlalchemy`, `fastapi`, `uvicorn`, `pydantic` v2
- **Quality, CI & Packaging:** `pytest`, `httpx`, `ruff`, Docker (non-root `appuser` UID `1000`), Docker Compose, GitHub Actions

```text
mlops-classification-pipeline/
├── .github/workflows/ci.yml   # lint-and-test + docker-build CI jobs
├── Dockerfile                 # Multi-stage non-root image (python:3.11-slim AS base)
├── docker-compose.yml         # API service definition on port 8000
├── app/
│   ├── main.py                # FastAPI endpoints & custom validation/error handlers
│   ├── model_loader.py        # Singleton ModelLoader + startup warmup
│   ├── monitoring.py          # Statistical-summary JSONL logging (no raw PII)
│   └── schemas.py             # Pydantic v2 CancerFeatures (non-negative bounds, extra="forbid")
├── src/
│   ├── data.py                # Dataset loader & stratified split
│   ├── validation.py          # Raw, split, and inference feature validation
│   ├── preprocessing.py       # StandardScaler scikit-learn Pipeline builder
│   ├── train.py               # CV, champion selection, MLflow logging, artifact export
│   ├── evaluate.py            # Metrics computation & confusion matrix plotting
│   └── predict.py             # Model/metadata reload & inference helpers
├── scripts/
│   ├── run_training.py        # Executes full training + MLflow registration
│   ├── verify_model.py        # Smoke-checks saved models/model.joblib & metadata.json
│   └── inspect_monitoring.py  # Summarizes logs/prediction_logs.jsonl
├── models/                    # model.joblib, metadata.json
├── reports/                   # confusion_matrix.png, confusion_matrix_random_forest.png
├── docs/screenshots/          # Captured MLflow & FastAPI screenshots
├── tests/                     # 38 unit & API integration tests + sample_request.json
├── pyproject.toml             # Ruff & Pytest configuration
├── requirements.txt           # Bounded dependencies
└── LICENSE                    # MIT License
```

---

## Installation & Local Execution

### 1. Setup Virtual Environment (Python 3.11)
```bash
git clone https://github.com/ramritheesh/mlops-classification-pipeline.git
cd mlops-classification-pipeline

python3.11 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip check
```

### 2. Optional: Retrain & Inspect MLflow
```bash
python scripts/run_training.py
mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000
```
*(Running `run_training.py` writes `mlruns.db`, `mlruns/`, and refreshed `models/` + `reports/` artifacts locally.)*

### 3. Verify Exported Model Artifact
```bash
python scripts/verify_model.py
```

### 4. Start the FastAPI Service
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### API Endpoints & Example Call

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Service metadata and disclaimer |
| `GET` | `/health` | Readiness and model-loaded status (`200` / `503`) |
| `GET` | `/model-info` | Active model governance metadata and metrics |
| `POST` | `/predict` | Single-sample prediction (30 non-negative floats; extra fields forbidden) |
| `POST` | `/predict/batch` | Batch prediction (`1 <= N <= 100`) |
| `GET` | `/monitoring/summary` | Request counts, class distribution, and average latency from local logs |

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @tests/sample_request.json
```

---

## Testing, Linting & CI

### Local CLI Verification (Python `3.11.4` venv)

```bash
pip check
ruff check .
ruff format --check .
pytest -v
python scripts/verify_model.py
```
- **Observed CLI Results:**
  - `pip check`: `No broken requirements found.`
  - `ruff check .` & `ruff format --check .`: Passed (`21` Python files formatted cleanly).
  - `pytest -v`: **38 passed** (`test_api.py`, `test_data_validation.py`, `test_pipeline.py`).
  - `python scripts/verify_model.py`: Passed single and 5-sample batch reload checks (`0.9825` recorded accuracy).

### Internal Training Smoke Check
- Running `train_and_evaluate_pipeline(...)` directly in an isolated temporary directory completed end-to-end with `0.9825` test accuracy.

### Docker & GitHub Actions CI
```bash
docker compose config -q
docker build -t mlops-classification-pipeline:latest .
docker compose up -d
```
`.github/workflows/ci.yml` runs two jobs on `push` and `pull_request` to `main`, and both jobs pass on `main` in GitHub Actions (`ubuntu-latest`):
1. `lint-and-test`: `pip check`, `ruff check .`, `ruff format --check .`, `pytest -v`, and `python scripts/verify_model.py` (lightweight artifact validation without full retraining on every push).
2. `docker-build`: `docker compose config -q`, `docker build`, container startup, and `/health` + `/predict` checks.

*(Locally, `docker compose config -q` passed, while live `docker build` and container runtime execution were not run locally because Docker Desktop was not running.)*

---

## Limitations & Known Issues

- **Benchmark Dataset Scope:** The 569-row Wisconsin dataset is a small, static benchmark; metrics reflect educational MLOps verification rather than clinical generalization.
- **SQLite MLflow Backend:** `sqlite:///mlruns.db` is single-node only; concurrent multi-worker training requires switching to PostgreSQL or a remote MLflow tracking server.
- **Ground-Truth Drift Monitoring:** `/monitoring/summary` tracks request volume, class distribution, and local latency; true accuracy and concept drift require delayed ground-truth label ingestion.
- **Docker Local Runtime:** Live container build and execution require Docker Desktop locally or GitHub Actions `ubuntu-latest`.

---

## License & Author

Licensed under the [MIT License](LICENSE).

**Ram Ritheesh**
- GitHub: [github.com/ramritheesh](https://github.com/ramritheesh)
- LinkedIn: [linkedin.com/in/k-v-ram-ritheesh-068122300](https://www.linkedin.com/in/k-v-ram-ritheesh-068122300/)
