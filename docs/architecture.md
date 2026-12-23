# ModelWatch System & Monitoring Engine Architecture

## Logical Data Flow

```text
ML Model Service / Python SDK / Demo Simulator
                    │
                    ▼
       POST /api/v1/predictions(/batch)
       POST /api/v1/ground-truth(/batch)
                    │
                    ▼
   Validation, Deduplication & Ingestion Telemetry
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
  PostgreSQL / SQLite     Celery + Redis (or Local Async Runner)
                               │
                               ▼
                 Standalone Monitoring Engine
             (backend/app/monitoring/* — UI-agnostic)
                               │
       ┌───────────┬───────────┼───────────┬───────────┐
       ▼           ▼           ▼           ▼           ▼
   Data Drift  Pred Drift  Performance  Quality   Operational
                               │
                               ▼
              Alert Engine + Recommendations Engine
                               │
                               ▼
                         FastAPI REST API
                               │
                               ▼
                      React + TypeScript UI
```

## Module Boundaries

1. **`backend/app/monitoring/` (Decoupled Core)**
   - Contains zero FastAPI or React imports.
   - `profiling.py`: CSV/Parquet/JSON baseline loader, type inference, quantile binning, summary profiling.
   - `drift.py`: Feature drift computation (PSI, KS, JS, Wasserstein, assumption-checked Chi-square, FDR adjustment).
   - `prediction_drift.py`: Output distribution & confidence monitoring with explicit non-causality caveats.
   - `performance.py`: Verified classification & regression metrics, confusion matrix, calibration bins, Wilson CIs.
   - `quality.py`: Missingness, type, range, unknown category, duplicate, infinite, schema checks + DataDoctor codes.
   - `operational.py`: Serving latency vs ingestion processing latency separation and throughput buckets.
   - `recommendations.py`: Deterministic, evidence-backed investigation and retraining advisor.
   - `evidently_adapter.py`: Optional Evidently cross-check bridge.

2. **`backend/app/explainability/`**
   - `shap_explainer.py`: TreeExplainer / LinearExplainer integration for registered scikit-learn artifacts; honest statistical fallback (Spearman / correlation ratio & baseline z-scores) when no artifact is attached.

3. **`backend/app/alerts/`**
   - `engine.py`: Rule evaluation, fingerprint deduplication, cooldown enforcement, incident lifecycle, and optional webhook delivery.

4. **`backend/app/workers/`**
   - `celery_app.py` & `tasks.py`: Redis-backed Celery workers in Docker/production, with `CELERY_EAGER=true` + FastAPI background task fallback for zero-infrastructure local development.

5. **`simulator/` & `sdk/python/`**
   - Real trained scikit-learn models tracked in MLflow + controllable scenario simulator passing every event through the exact production API pipeline.
   - Standalone `modelwatch-sdk` Python package wrapping HTTP ingestion and inference timing.
