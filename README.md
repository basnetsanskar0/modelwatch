# ModelWatch — Machine Learning Observability Platform

**Models Change. Stay Ahead.**

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-6366F1?style=for-the-badge&logo=github)](https://basnetsanskar0.github.io/modelwatch/)
[![Deploy to Render](https://img.shields.io/badge/Deploy_Full_Stack-Render_Free_Tier-10B981?style=for-the-badge&logo=render)](https://render.com/deploy?repo=https://github.com/basnetsanskar0/modelwatch)
[![CI](https://github.com/basnetsanskar0/modelwatch/actions/workflows/ci.yml/badge.svg)](https://github.com/basnetsanskar0/modelwatch/actions/workflows/ci.yml)

> **Launch Live Now:** Open the interactive dashboard directly on **[GitHub Pages](https://basnetsanskar0.github.io/modelwatch/)** (runs a real in-browser statistical drift, performance, alerting, and scenario engine with zero setup), or deploy the full Python + FastAPI + scikit-learn + SHAP + MLflow container via **Render Blueprint** (`render.yaml`) or **GitHub Codespaces**.

ModelWatch is a full-stack, open-source machine learning observability platform for monitoring deployed models, detecting statistical data and prediction drift, tracking verified ground-truth performance, diagnosing production data quality, explaining model behavior with SHAP, comparing MLflow-tracked versions, and managing deduplicated incidents.

Built for local, zero-paid-API execution as well as containerized PostgreSQL + Redis + Celery deployment.

---

## Screenshots

| Command Center (Dark Mode) | Feature Drift Explorer Heatmap |
| :---: | :---: |
| ![Overview Dashboard](docs/screenshots/overview-dashboard.png) | ![Drift Explorer Heatmap](docs/screenshots/drift-explorer-heatmap.png) |

| Real SHAP TreeExplainer Attribution | Incidents & Statistical Evidence |
| :---: | :---: |
| ![SHAP Explainability](docs/screenshots/shap-explainability.png) | ![Incidents Management](docs/screenshots/incidents-management.png) |

| Individual Prediction Local SHAP Drawer | Light Precision Theme |
| :---: | :---: |
| ![Local SHAP Drawer](docs/screenshots/prediction-local-shap.png) | ![Overview Light Mode](docs/screenshots/overview-light-mode.png) |

---

## Problem Statement

Machine learning models degrade silently after deployment due to covariate shifts, concept drift, upstream schema breaks, unseen categorical values, delayed labels, and serving latency regressions. ModelWatch is engineered to answer four operational questions from real backend telemetry:

1. **Is my model still healthy?**
2. **What has changed since deployment?**
3. **Why might the model be degrading?**
4. **What should I investigate or do next?**

---

## Key Capabilities

- **Model Registry & Versioning**: Register binary classification, multiclass classification, and regression models—with or without uploading model artifacts. Tracks versions and training metrics in local **MLflow**.
- **Immutable Baseline Management**: Upload CSV, Parquet, or JSON reference datasets with automatic feature type inference, user type overrides, statistical profiling, and explicit versioned replacement (retaining historical baselines so drift is never concealed).
- **Idempotent Prediction & Delayed Ground-Truth Ingestion**: REST API and installable **Python SDK** (`sdk/python`) with single/batch endpoints, `(model_id, prediction_id)` deduplication, schema validation, and delayed ground-truth matching.
- **Rigorous Statistical Drift Detection**:
  - Numerical: Population Stability Index (PSI), two-sample Kolmogorov–Smirnov test, Jensen–Shannon divergence, and std-normalized Wasserstein distance.
  - Categorical: PSI (with `<UNKNOWN>` bucket), Jensen–Shannon divergence, and assumption-checked Chi-square tests.
  - Benjamini–Hochberg FDR multiple-testing correction, minimum-sample gating, and explicit distinction between statistical significance and practical effect size.
- **Prediction Drift vs. Verified Performance**: Monitors output & confidence shifts separately from verified ground-truth metrics (Accuracy with 95% Wilson CI, Precision, Recall, F1, ROC-AUC, Brier, ECE, Confusion Matrix, Calibration Curve; Regression MAE, RMSE, R², Residual Distribution). Never fabricates accuracy when labels are absent.
- **Data Quality Diagnostics (DataDoctor-Ready)**: Detects missingness, type mismatches, out-of-range numericals, unknown categories, duplicate events, infinite values, and schema changes—with DataDoctor-compatible finding codes and JSON export.
- **Real SHAP Explainability + Honest Fallback**: Computes global mean `|SHAP|` importance and local per-prediction attributions via `TreeExplainer` / `LinearExplainer` when artifacts are attached, and falls back transparently to statistical diagnostics when monitoring prediction-only models.
- **Operational Telemetry**: Explicitly separates model-serving latency (`latency_ms`: P50, P95, P99) from ModelWatch ingestion overhead (`ingestion_ms`), alongside throughput and failed ingestion counts.
- **Alerting, Deduplication & Evidence-Backed Recommendations**: Fingerprint-deduplicated incidents with configurable cooldowns, acknowledgement/resolution workflows, optional webhooks, and a transparent rule-based recommendation engine that never triggers retraining from a single drift alert.
- **Interactive Demo Mode**: Ships with 3 real trained scikit-learn models (*Customer Churn Classifier* with v1.0.0 & v1.1.0, *Loan Default Risk Classifier* on synthetic data, and *Energy Consumption Regressor*) plus a live scenario simulator (`healthy`, `gradual_drift`, `sudden_drift`, `prediction_drift`, `performance_degradation`, `schema_errors`, `latency_spike`) routed through the exact production ingestion and monitoring pipeline.

---

## System Architecture

```text
ML Model Service / Python SDK / Demo Simulator
                    │
                    ▼
       Prediction & Ground-Truth API
                    │
                    ▼
   Validation, Deduplication & Telemetry
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
  PostgreSQL / SQLite     Celery + Redis (or Local Async)
                               │
                               ▼
              Standalone Monitoring Engine
       ┌───────────┬───────────┼───────────┬───────────┐
       ▼           ▼           ▼           ▼           ▼
   Data Drift  Pred Drift  Performance  Quality   Operational
                               │
                               ▼
              Alert Engine + Recommendations
                               │
                               ▼
                         FastAPI API
                               │
                               ▼
                   React + TypeScript UI
```

---

## Technology Stack

- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, TanStack Query, TanStack Table, Motion, Lucide Icons
- **Backend**: Python 3.10+, FastAPI, Pydantic v2, SQLAlchemy 2.0, Alembic, Pandas, NumPy, SciPy, Scikit-learn
- **ML & Observability**: SHAP, MLflow, Evidently adapter, custom decoupled SciPy/NumPy monitoring engine
- **Infrastructure**: PostgreSQL 16, Redis 7, Celery, Docker & Docker Compose, GitHub Actions CI

---

## Local Setup & Quickstart

### Option A: Zero-Dependency Local Run (Recommended for Fast Local Demo)

```bash
# 1. Clone repository
git clone https://github.com/basnetsanskar0/modelwatch.git
cd modelwatch
cp .env.example .env

# 2. Backend setup & launch
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload --port 8000

# 3. Frontend setup & launch (new terminal)
cd frontend
npm install
npm run dev
```

Open **`http://127.0.0.1:5173`** (Dashboard) and **`http://127.0.0.1:8000/docs`** (Interactive OpenAPI docs).

### Option B: Full Containerized Stack (PostgreSQL + Redis + Celery + Nginx)

```bash
cp .env.example .env
docker compose up --build
```

Open **`http://localhost:3000`** (Frontend) and **`http://localhost:8000/docs`** (Backend).

---

## Demo Walkthrough

1. Open the **Overview Dashboard** (`/`). On startup, ModelWatch trains 3 deterministic scikit-learn models, logs them to local MLflow, uploads holdout baselines, and streams initial evaluation windows through the real API.
2. Use the **Live Demo Traffic Simulator** bar to select a model (e.g., *Customer Churn* or *Loan Default Risk*) and launch **`Sudden Data Drift`**, **`Performance Degradation`**, **`Schema Errors`**, or **`Latency Spike`**.
3. Click any model to open its **9-tab Model Detail** workspace: inspect **Performance** (confusion matrix, calibration curve, Wilson CIs), **Data Drift** (PSI/KS/JS/Wasserstein & overlaid distributions), **Explainability** (real TreeSHAP), **Feature Analysis** (DataDoctor JSON export), **Operational**, **Alerts**, and **Settings**.
4. Explore **Drift Explorer** (`/drift`), **Version Compare** (`/compare` — Customer Churn `v1.0.0` vs `v1.1.0`), **Prediction Explorer** (`/predictions` — click any row for local SHAP + delayed ground truth submission), and **Incidents & Alerts** (`/incidents`).
5. Click **Reset Demo** at any time to restore a clean reproducible demo state.

---

## Python SDK & API Integration

Install the included lightweight SDK:

```bash
pip install -e ./sdk/python
```

```python
from modelwatch import ModelWatchClient

with ModelWatchClient(base_url="http://127.0.0.1:8000/api/v1", api_key="mw-dev-key-local") as mw:
    with mw.track_inference() as timer:
        prediction = int(model.predict([row])[0])
        confidence = float(model.predict_proba([row]).max())

    mw.log_prediction(
        model_id="customer-churn",
        model_version="1.1.0",
        prediction_id="pred-001",
        features={
            "monthly_charges": 85.5,
            "tenure_months": 14,
            "support_tickets_30d": 2,
            "usage_hours_week": 16.4,
            "contract_type": "monthly",
            "payment_method": "credit_card",
        },
        prediction=prediction,
        confidence=confidence,
        latency_ms=timer["latency_ms"],
    )

    # Submit delayed actual outcome later
    mw.log_ground_truth(model_id="customer-churn", prediction_id="pred-001", actual_value=1)
```

---

## Testing

```bash
# Backend: statistical drift, false-positive stability, quality, dedup, delayed labels, SHAP, SDK, E2E
cd backend
python -m pytest -v
ruff check app tests

# Frontend: Vitest UI tests + TypeScript production build
cd frontend
npm test
npm run build
```

---

## Documentation

- [Architecture & Monitoring Engine](docs/architecture.md)
- [Database Schema & Retention Policy](docs/database_schema.md)
- [Statistical Methodology & Monitoring Limitations](docs/statistical_methodology.md)
- [REST API Reference](docs/api_reference.md)
- [Deployment & Development Workflow](docs/deployment_and_workflow.md)

---

## Security & Known Limitations

- **Local Demo vs. Production**: A local demonstration deployment is not equivalent to a hardened multi-tenant production service. Production rollouts should enforce TLS, secret-manager key rotation, RBAC/SSO, network isolation, and PII scrubbing before feature ingestion.
- **SHAP Scope**: True SHAP explanations require a compatible serialized scikit-learn artifact; prediction-only models transparently use statistical feature-output diagnostics instead.
- **No Auto-Retraining**: ModelWatch intentionally stops at evidence-backed recommendations and challenger comparison rather than triggering unsupervised retraining or deployment.

## Roadmap

- Multi-tenant RBAC and OIDC/SSO authentication.
- Streaming Kafka / PubSub ingestion connectors.
- Native NLP embedding drift and LLM/GenAI hallucination & token-cost observability.
- Cohort fairness & sliced performance disparity audits.
- Direct two-way DataDoctor pipeline sync.

## License

MIT — see [LICENSE](LICENSE).
