# ModelWatch REST API Reference

Base URL (local): `http://127.0.0.1:8000/api/v1`  
Interactive OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs`

All `/api/v1/*` endpoints require header `X-API-Key: <key>` (or `Authorization: Bearer <key>`).

## Endpoints

### System
- `GET /health` — Unauthenticated liveness probe.

### Overview & Models
- `GET /api/v1/dashboard/overview` — Aggregated KPIs, model health cards, sparklines, recent drift, active incidents, volume series.
- `GET /api/v1/models` — List registered models (`?search=&model_type=&health=`).
- `POST /api/v1/models` — Register a new model & initial version.
- `GET /api/v1/models/{model_id}` — Model metadata, versions, and monitoring config.
- `DELETE /api/v1/models/{model_id}` — Remove model and cascade associated records.
- `POST /api/v1/models/{model_id}/versions` — Add a new model version (optionally setting active).
- `PUT /api/v1/models/{model_id}/config` — Update drift thresholds, windows, cooldowns, and webhook URL.
- `GET /api/v1/models/{model_id}/compare` — Side-by-side version comparison (`?compare_with_model_id=` for compatible models).

### Baseline Datasets
- `GET /api/v1/models/{model_id}/baselines` — List active and archived historical baselines.
- `POST /api/v1/models/{model_id}/baselines` — Multipart upload (`file`, `name`, `notes`, `model_version`, `type_overrides_json`) supporting CSV, Parquet, and JSON.
- `PATCH /api/v1/models/{model_id}/baselines/{baseline_id}/types` — Override inferred feature types and recompute profiles.

### Prediction & Ground-Truth Ingestion
- `POST /api/v1/predictions` — Ingest a single prediction event (idempotent on `(model_id, prediction_id)`).
- `POST /api/v1/predictions/batch` — Batch ingest up to 5,000 events.
- `GET /api/v1/predictions` — Paginated, filterable Prediction Explorer.
- `GET /api/v1/predictions/{event_id}` — Inspect a single prediction event.
- `POST /api/v1/ground-truth` — Attach a delayed actual outcome to a prediction.
- `POST /api/v1/ground-truth/batch` — Batch attach delayed actual outcomes.

### Monitoring, Drift, Explainability & DataDoctor Export
- `POST /api/v1/models/{model_id}/evaluate` — Trigger synchronous or asynchronous (`run_async: true`) evaluation.
- `GET /api/v1/models/{model_id}/monitoring/latest` — Latest drift, prediction drift, performance, quality, telemetry, and recommendations.
- `GET /api/v1/models/{model_id}/monitoring/history` — Historical evaluation time-series.
- `GET /api/v1/drift/explorer` — Cross-model or single-model feature drift matrix.
- `GET /api/v1/models/{model_id}/explainability/global` — Global SHAP importance or statistical fallback.
- `GET /api/v1/predictions/{event_id}/explain` — Local SHAP explanation or baseline z-score fallback.
- `GET /api/v1/models/{model_id}/quality/datadoctor-export` — DataDoctor-compatible findings JSON.
- `GET /api/v1/jobs` — Background evaluation job history.

### Alerts, Incidents & Demo Simulator
- `GET /api/v1/incidents` — Filter incidents by `model_id`, `status`, `severity`.
- `POST /api/v1/incidents/{incident_id}/action` — `acknowledge`, `resolve`, or `reopen` with optional note.
- `GET /api/v1/models/{model_id}/alert-rules` / `POST` / `PATCH` / `DELETE` — Manage alert rules.
- `GET /api/v1/simulator/scenarios` — List demo scenarios.
- `POST /api/v1/simulator/run` — Execute a simulation scenario through the real pipeline.
- `POST /api/v1/simulator/reset` — Restore clean deterministic demo environment.
