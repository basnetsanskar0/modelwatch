"""Demo bootstrap, reset, and scenario simulation service routing all events through real ingestion & monitoring."""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.alerts.engine import create_default_alert_rules
from app.core.config import get_settings
from app.models.entities import (
    IngestionFailure,
    MLModel,
    ModelVersion,
    MonitoringConfig,
)
from app.schemas.api import GroundTruthIn, PredictionEventIn
from app.services.ingestion_service import (
    ingest_ground_truth_outcomes,
    ingest_prediction_events,
    resolve_model,
    resolve_model_version,
    save_reference_baseline,
)
from app.services.mlflow_service import log_model_version_to_mlflow
from app.services.monitoring_service import run_monitoring_evaluation

# Ensure repository root is importable for simulator package
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from simulator.generators.datasets import DEMO_MODEL_SPECS  # noqa: E402
from simulator.models.trainer import score_dataframe_with_artifact, train_and_save_demo_model  # noqa: E402


def simulate_scenario_batch(
    db: Session,
    model_slug: str,
    scenario: str = "healthy",
    count: int = 120,
    include_ground_truth: bool = True,
    run_evaluation: bool = True,
    seed: int | None = None,
    version_override: str | None = None,
    timestamp_offset_hours: float = 0.0,
) -> dict[str, Any]:
    """Generate realistic predictions under a controlled scenario and pass them through the real API pipeline."""
    spec = DEMO_MODEL_SPECS.get(model_slug)
    if spec is None:
        raise ValueError(f"Simulator only supports demo models: {', '.join(DEMO_MODEL_SPECS.keys())}")

    model = resolve_model(db, model_slug)
    if model is None:
        raise ValueError(f"Demo model '{model_slug}' is not initialized. Run demo bootstrap first.")

    mv = resolve_model_version(db, model, version_override)
    if mv is None or not mv.artifact_path:
        raise ValueError(f"Demo model '{model_slug}' has no trained artifact.")

    eff_seed = seed if seed is not None else int(uuid.uuid4().int % 100000)
    rng = np.random.default_rng(eff_seed)
    gen_fn = spec["generator"]
    df = gen_fn(n=count, seed=eff_seed, scenario=scenario)

    feature_cols = list(spec["feature_schema"].keys())
    preds, confs = score_dataframe_with_artifact(mv.artifact_path, feature_cols, df, model.model_type)

    base_lat = float(spec["base_latency_ms"])
    if scenario == "latency_spike":
        latencies = rng.lognormal(mean=np.log(240.0), sigma=0.35, size=count).clip(95.0, 950.0)
    else:
        latencies = rng.lognormal(mean=np.log(base_lat), sigma=0.22, size=count).clip(8.0, 140.0)

    now = datetime.now(timezone.utc) - timedelta(hours=timestamp_offset_hours)
    batch_tag = uuid.uuid4().hex[:8]
    pred_events: list[PredictionEventIn] = []
    gt_events: list[GroundTruthIn] = []

    for i in range(count):
        ev_ts = now - timedelta(minutes=float((count - i) * 1.2))
        row_feats = {col: df.iloc[i][col] for col in feature_cols}
        # Convert numpy scalars to native Python types
        row_feats = {
            k: (v.item() if hasattr(v, "item") else v) for k, v in row_feats.items()
        }

        # Inject explicit schema errors on a fraction of rows during schema_errors scenario
        if scenario == "schema_errors":
            if i % 5 == 0:
                row_feats[feature_cols[0]] = None
            elif i % 7 == 0:
                row_feats[feature_cols[1]] = "corrupted_string"
            elif i % 9 == 0:
                row_feats.pop(feature_cols[2], None)
            elif i % 11 == 0:
                row_feats["unexpected_upstream_col"] = "v2_flag"

        pred_id = f"sim-{model_slug[:5]}-{scenario[:6]}-{batch_tag}-{i:04d}"
        pred_val = float(round(float(preds[i]), 3)) if model.model_type == "regression" else int(preds[i])
        conf_val = float(round(float(confs[i]), 4)) if confs is not None else None
        if scenario == "prediction_drift" and conf_val is not None:
            conf_val = float(round(max(0.51, conf_val - 0.14), 4))

        pred_events.append(
            PredictionEventIn(
                model_id=model.slug,
                model_version=mv.version,
                prediction_id=pred_id,
                timestamp=ev_ts,
                features=row_feats,
                prediction=pred_val,
                confidence=conf_val,
                latency_ms=round(float(latencies[i]), 2),
                is_simulated=True,
                scenario_tag=scenario,
            )
        )

        # Attach delayed ground-truth for realistic coverage (~85% unless omitted)
        if include_ground_truth and (i % 7 != 0):
            actual_val = float(df.iloc[i]["target"]) if model.model_type == "regression" else int(df.iloc[i]["target"])
            gt_events.append(
                GroundTruthIn(
                    model_id=model.slug,
                    prediction_id=pred_id,
                    actual_value=actual_val,
                    label_timestamp=ev_ts + timedelta(minutes=25),
                    metadata={"source": "demo_simulator", "scenario": scenario},
                )
            )

    ing_res = ingest_prediction_events(db, pred_events)
    gt_res = ingest_ground_truth_outcomes(db, gt_events) if gt_events else None

    eval_run = None
    if run_evaluation:
        eval_run = run_monitoring_evaluation(
            db,
            model=model,
            model_version=mv,
            window_hours=48,
            trigger_type="simulator",
        )

    return {
        "model_slug": model.slug,
        "model_version": mv.version,
        "scenario": scenario,
        "events_ingested": ing_res.accepted,
        "validation_warnings": ing_res.validation_warnings,
        "ground_truth_matched": gt_res.matched if gt_res else 0,
        "evaluation_run_id": eval_run.id if eval_run else None,
        "overall_health": eval_run.overall_health if eval_run else model.current_health,
        "summary": eval_run.summary_json if eval_run else {},
    }


def bootstrap_demo_environment(db: Session, force_reset: bool = False) -> dict[str, Any]:
    """Idempotently initialize (or reset) all 3 demo models, baselines, MLflow runs, and realistic telemetry."""
    existing_demos = db.scalars(select(MLModel).where(MLModel.is_demo.is_(True))).all()
    if existing_demos and not force_reset:
        return {"status": "already_initialized", "models": [m.slug for m in existing_demos]}

    if force_reset:
        for m in existing_demos:
            db.delete(m)
        db.execute(delete(IngestionFailure))
        db.commit()

    settings = get_settings()
    artifacts_dir = settings.storage_path / "artifacts"
    now = datetime.now(timezone.utc)
    created_models: list[str] = []

    for slug, spec in DEMO_MODEL_SPECS.items():
        is_reg = spec["model_type"] == "regression"
        model = MLModel(
            slug=slug,
            name=spec["name"],
            description=spec["description"],
            model_type=spec["model_type"],
            prediction_task=spec["prediction_task"],
            framework=spec["framework"],
            owner=spec["owner"],
            tags=spec["tags"],
            is_demo=True,
            current_health="healthy",
        )
        db.add(model)
        db.flush()

        cfg = MonitoringConfig(
            model_id=model.id,
            drift_window_hours=72,
            min_sample_size=30,
            psi_warning_threshold=0.10,
            psi_critical_threshold=0.25,
            perf_primary_metric="r2" if is_reg else "f1",
            perf_warning_threshold=0.75 if is_reg else 0.78,
            perf_critical_threshold=0.58 if is_reg else 0.70,
            latency_p95_warning_ms=110.0,
            latency_p95_critical_ms=220.0,
        )
        db.add(cfg)
        create_default_alert_rules(db, model)
        db.commit()

        # Train v1.0.0 baseline model
        gen_fn = spec["generator"]
        train_df = gen_fn(n=1200, seed=42 if slug == "customer-churn" else (104 if slug == "loan-default-risk" else 207))
        art_path_v1, metrics_v1, base_df_v1 = train_and_save_demo_model(
            slug=slug,
            version="1.0.0",
            model_type=spec["model_type"],
            feature_schema=spec["feature_schema"],
            df=train_df,
            artifacts_dir=artifacts_dir,
            n_estimators=55,
            max_depth=5,
            random_state=42,
        )
        mlflow_run_v1 = log_model_version_to_mlflow(
            experiment_name=f"modelwatch-{slug}",
            run_name=f"{slug}-v1.0.0",
            params={"version": "1.0.0", "n_estimators": 55, "max_depth": 5, "framework": "scikit-learn"},
            metrics=metrics_v1,
            tags={"demo": "true", "model_slug": slug},
        )

        # For customer-churn, create TWO versions (v1.0.0 archived + v1.1.0 active) to power Model Comparison!
        has_v2 = slug == "customer-churn"
        mv1 = ModelVersion(
            model_id=model.id,
            version="1.0.0",
            status="archived" if has_v2 else "active",
            deployed_at=now - timedelta(days=24),
            feature_schema=spec["feature_schema"],
            output_schema=spec["output_schema"],
            mlflow_run_id=mlflow_run_v1,
            mlflow_experiment_name=f"modelwatch-{slug}",
            artifact_path=str(art_path_v1),
            training_metrics=metrics_v1,
            is_active=not has_v2,
        )
        db.add(mv1)
        db.commit()
        db.refresh(mv1)

        save_reference_baseline(
            db=db,
            model=model,
            model_version=mv1,
            name=f"{spec['name']} v1.0.0 Reference Baseline",
            file_bytes=base_df_v1.to_csv(index=False).encode("utf-8"),
            source_format="csv",
            notes="Holdout validation cohort logged at v1.0.0 deployment.",
        )

        if has_v2:
            art_path_v2, metrics_v2, base_df_v2 = train_and_save_demo_model(
                slug=slug,
                version="1.1.0",
                model_type=spec["model_type"],
                feature_schema=spec["feature_schema"],
                df=train_df,
                artifacts_dir=artifacts_dir,
                n_estimators=100,
                max_depth=8,
                random_state=99,
            )
            mlflow_run_v2 = log_model_version_to_mlflow(
                experiment_name=f"modelwatch-{slug}",
                run_name=f"{slug}-v1.1.0",
                params={"version": "1.1.0", "n_estimators": 100, "max_depth": 8, "framework": "scikit-learn"},
                metrics=metrics_v2,
                tags={"demo": "true", "model_slug": slug},
            )
            mv2 = ModelVersion(
                model_id=model.id,
                version="1.1.0",
                status="active",
                deployed_at=now - timedelta(days=6),
                feature_schema=spec["feature_schema"],
                output_schema=spec["output_schema"],
                mlflow_run_id=mlflow_run_v2,
                mlflow_experiment_name=f"modelwatch-{slug}",
                artifact_path=str(art_path_v2),
                training_metrics=metrics_v2,
                is_active=True,
            )
            db.add(mv2)
            db.commit()
            db.refresh(mv2)

            save_reference_baseline(
                db=db,
                model=model,
                model_version=mv2,
                name=f"{spec['name']} v1.1.0 Reference Baseline",
                file_bytes=base_df_v2.to_csv(index=False).encode("utf-8"),
                source_format="csv",
                notes="Updated reference cohort for v1.1.0 challenger promotion.",
            )

        created_models.append(slug)

    # Seed realistic, multi-window production history through the REAL ingestion & monitoring pipeline
    # 1. Customer Churn: v1.0.0 historical healthy window + v1.1.0 healthy then gradual drift
    simulate_scenario_batch(
        db, "customer-churn", scenario="healthy", count=110, seed=1001, version_override="1.0.0", timestamp_offset_hours=30
    )
    simulate_scenario_batch(
        db, "customer-churn", scenario="healthy", count=110, seed=1002, version_override="1.1.0", timestamp_offset_hours=14
    )
    simulate_scenario_batch(
        db, "customer-churn", scenario="gradual_drift", count=130, seed=1003, version_override="1.1.0", timestamp_offset_hours=0
    )

    # 2. Loan Default Risk: Healthy model baseline & clean production traffic
    simulate_scenario_batch(
        db, "loan-default-risk", scenario="healthy", count=120, seed=2001, timestamp_offset_hours=12
    )
    simulate_scenario_batch(
        db, "loan-default-risk", scenario="healthy", count=110, seed=2002, timestamp_offset_hours=0
    )

    # 3. Energy Consumption Regressor: Healthy window followed by heatwave drift & degradation
    simulate_scenario_batch(
        db, "energy-consumption", scenario="healthy", count=110, seed=3001, timestamp_offset_hours=16
    )
    simulate_scenario_batch(
        db, "energy-consumption", scenario="gradual_drift", count=125, seed=3002, timestamp_offset_hours=0
    )

    return {"status": "initialized", "models": created_models}
