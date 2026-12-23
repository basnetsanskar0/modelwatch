# Database Schema Reference

ModelWatch persists application state across 15 relational tables managed via SQLAlchemy 2.0 and Alembic (`backend/migrations/versions/0001_initial.py`), supporting PostgreSQL 16 (production/Docker) and SQLite WAL (local quickstart).

## Core Tables

| Table | Purpose | Key Constraints & Indexes |
| --- | --- | --- |
| `models` | Registered ML models & current health summary | `UNIQUE(slug)`, `INDEX(slug)` |
| `model_versions` | Versioned schemas, MLflow Run IDs, artifact paths, training metrics | `UNIQUE(model_id, version)`, `INDEX(model_id, is_active)` |
| `reference_datasets` | Immutable reference baseline metadata, file path, feature/prediction profiles | `INDEX(model_version_id, is_active)`; replacements archive prior baselines via `superseded_at` |
| `prediction_events` | Ingested production inference records with serving & ingestion latency | `UNIQUE(model_id, prediction_id)` (dedup), `INDEX(model_id, timestamp)` |
| `ground_truth_outcomes` | Delayed actual outcomes matched to `prediction_events` | `UNIQUE(prediction_event_id)`, `INDEX(model_id, label_timestamp)` |
| `monitoring_configs` | Per-model drift windows, thresholds, FDR mode, cooldowns, webhook URL | `UNIQUE(model_id)` |
| `evaluation_runs` | Audit log of each monitoring evaluation window & aggregated summary | `INDEX(model_id, completed_at)` |
| `performance_metrics` | Verified classification/regression metrics, CIs, ground-truth coverage | `INDEX(model_id, computed_at)` |
| `feature_drift_results` | Per-feature PSI, KS, JS, Wasserstein, raw/adjusted p-values, histograms | `INDEX(model_id, feature_name, computed_at)` |
| `prediction_drift_results` | Output & confidence distribution shifts and class rate deltas | `INDEX(model_id, computed_at)` |
| `data_quality_findings` | Schema, null, range, type, unknown-category, duplicate issues + DataDoctor codes | `INDEX(model_id, computed_at)` |
| `alert_rules` | Configurable per-model alert conditions, severities, and cooldowns | `INDEX(model_id)` |
| `incidents` | Deduplicated alert incidents with evidence JSON, occurrence count & lifecycle | `INDEX(model_id, status)`, `INDEX(fingerprint, created_at)` |
| `background_jobs` | Async Celery / background evaluation job status & results | `INDEX(status, created_at)` |
| `ingestion_failures` | Rejected, unknown-model, and duplicate ingestion telemetry | `INDEX(model_slug, created_at)` |

## Retention & Privacy Policy
- Deleting a model cascades cleanly across versions, baselines, events, evaluations, rules, and incidents (`ON DELETE CASCADE`).
- Configure `EVENT_RETENTION_DAYS` (default `90`) to bound production event retention.
- Never submit raw PII (SSNs, credit card numbers, raw emails) inside `features`; use hashed IDs or aggregated numerical/categorical features instead.
