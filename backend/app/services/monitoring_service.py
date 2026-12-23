"""Orchestrates full monitoring evaluation runs across drift, performance, quality, telemetry, alerts, and recommendations."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.alerts.engine import evaluate_alert_rules
from app.models.entities import (
    DataQualityFinding,
    EvaluationRun,
    FeatureDriftResult,
    IngestionFailure,
    MLModel,
    ModelVersion,
    MonitoringConfig,
    PerformanceMetric,
    PredictionDriftResult,
    PredictionEvent,
    ReferenceDataset,
)
from app.monitoring.drift import DriftThresholds, evaluate_dataset_drift
from app.monitoring.evidently_adapter import run_evidently_drift_summary
from app.monitoring.operational import evaluate_operational_metrics
from app.monitoring.performance import evaluate_performance
from app.monitoring.prediction_drift import evaluate_prediction_drift
from app.monitoring.profiling import load_dataframe_from_path
from app.monitoring.quality import evaluate_data_quality
from app.monitoring.recommendations import generate_recommendations


def _ensure_aware(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def run_monitoring_evaluation(
    db: Session,
    model: MLModel,
    model_version: ModelVersion | None = None,
    window_hours: int | None = None,
    trigger_type: str = "manual",
) -> EvaluationRun:
    """Execute end-to-end statistical monitoring for a model and persist all findings."""
    start_perf = time.perf_counter()

    if model_version is None:
        model_version = db.scalar(
            select(ModelVersion)
            .where(ModelVersion.model_id == model.id)
            .order_by(ModelVersion.is_active.desc(), ModelVersion.created_at.desc())
        )
    if model_version is None:
        raise ValueError(f"Model '{model.slug}' has no registered version.")

    cfg = db.scalar(select(MonitoringConfig).where(MonitoringConfig.model_id == model.id))
    if cfg is None:
        cfg = MonitoringConfig(model_id=model.id)
        db.add(cfg)
        db.flush()

    eff_window_hours = window_hours or cfg.drift_window_hours
    window_end = datetime.now(timezone.utc)
    window_start = window_end - timedelta(hours=eff_window_hours)

    baseline = db.scalar(
        select(ReferenceDataset)
        .where(
            ReferenceDataset.model_version_id == model_version.id,
            ReferenceDataset.is_active.is_(True),
        )
        .order_by(ReferenceDataset.created_at.desc())
    )
    # Fallback to latest active baseline for the model if specific version has none
    if baseline is None:
        baseline = db.scalar(
            select(ReferenceDataset)
            .where(ReferenceDataset.model_id == model.id, ReferenceDataset.is_active.is_(True))
            .order_by(ReferenceDataset.created_at.desc())
        )

    eval_run = EvaluationRun(
        model_id=model.id,
        model_version_id=model_version.id,
        reference_dataset_id=baseline.id if baseline else None,
        trigger_type=trigger_type,
        window_start=window_start,
        window_end=window_end,
        status="running",
        overall_health="unknown",
    )
    db.add(eval_run)
    db.flush()

    try:
        # Query production events in window for this model version
        events = db.scalars(
            select(PredictionEvent)
            .options(joinedload(PredictionEvent.ground_truth))
            .where(
                PredictionEvent.model_id == model.id,
                PredictionEvent.model_version_id == model_version.id,
                PredictionEvent.timestamp >= window_start,
                PredictionEvent.timestamp <= window_end,
            )
            .order_by(PredictionEvent.timestamp.asc())
        ).all()

        # If window has no events but historical events exist for this version, evaluate latest batch window
        if not events:
            events = db.scalars(
                select(PredictionEvent)
                .options(joinedload(PredictionEvent.ground_truth))
                .where(
                    PredictionEvent.model_id == model.id,
                    PredictionEvent.model_version_id == model_version.id,
                )
                .order_by(PredictionEvent.timestamp.desc())
                .limit(2000)
            ).all()
            events = list(reversed(events))
            if events:
                window_start = _ensure_aware(events[0].timestamp)
                window_end = _ensure_aware(events[-1].timestamp)
                eval_run.window_start = window_start
                eval_run.window_end = window_end

        eval_run.sample_size = len(events)

        # Count operational failures & duplicate attempts in window
        dup_attempts = db.scalar(
            select(func.count(IngestionFailure.id)).where(
                IngestionFailure.model_slug == model.slug,
                IngestionFailure.reason == "duplicate_prediction_id",
                IngestionFailure.created_at >= window_start,
            )
        ) or 0
        malformed_attempts = db.scalar(
            select(func.count(IngestionFailure.id)).where(
                IngestionFailure.model_slug == model.slug,
                IngestionFailure.reason != "duplicate_prediction_id",
                IngestionFailure.created_at >= window_start,
            )
        ) or 0

        # Load baseline DataFrame if available on disk
        baseline_df: pd.DataFrame | None = None
        if baseline is not None:
            try:
                baseline_df = load_dataframe_from_path(baseline.file_path, baseline.source_format)
            except Exception:
                baseline_df = None

        features_list = [e.features or {} for e in events]
        current_df = pd.DataFrame(features_list) if features_list else pd.DataFrame()

        thresholds = DriftThresholds(
            min_sample_size=cfg.min_sample_size,
            psi_warning=cfg.psi_warning_threshold,
            psi_critical=cfg.psi_critical_threshold,
            ks_alpha=cfg.ks_alpha,
            js_warning=cfg.js_warning_threshold,
            js_critical=cfg.js_critical_threshold,
            multiple_testing_correction=cfg.multiple_testing_correction,
        )

        # 1. Data Drift
        feature_drift_dicts: list[dict[str, Any]] = []
        if baseline is not None:
            feature_drift_dicts = evaluate_dataset_drift(
                baseline_df=baseline_df,
                baseline_profiles=baseline.feature_profiles or {},
                feature_types=baseline.feature_types or {},
                current_df=current_df,
                thresholds=thresholds,
            )
            for fd in feature_drift_dicts:
                db.add(
                    FeatureDriftResult(
                        evaluation_run_id=eval_run.id,
                        model_id=model.id,
                        **fd,
                    )
                )

        # 2. Prediction Drift
        pred_drift_dict: dict[str, Any] | None = None
        if baseline is not None and events:
            pred_series = pd.Series([e.prediction if model.model_type == "regression" else e.prediction_label for e in events])
            conf_series = pd.Series([e.confidence for e in events])
            pred_drift_dict = evaluate_prediction_drift(
                model_type=model.model_type,
                baseline_pred_profile=baseline.prediction_profile or {},
                baseline_df=baseline_df,
                current_predictions=pred_series,
                current_confidences=conf_series,
                thresholds=thresholds,
            )
            db.add(
                PredictionDriftResult(
                    evaluation_run_id=eval_run.id,
                    model_id=model.id,
                    **pred_drift_dict,
                )
            )

        # 3. Ground-Truth Performance Monitoring
        y_true: list[Any] = []
        y_pred: list[Any] = []
        y_conf: list[float | None] = []
        for e in events:
            if e.ground_truth is not None:
                if model.model_type == "regression":
                    if e.ground_truth.actual_value is not None and e.prediction is not None:
                        y_true.append(e.ground_truth.actual_value)
                        y_pred.append(e.prediction)
                        y_conf.append(e.confidence)
                else:
                    actual_v = e.ground_truth.actual_label if e.ground_truth.actual_label is not None else e.ground_truth.actual_value
                    pred_v = e.prediction_label if e.prediction_label is not None else e.prediction
                    if actual_v is not None and pred_v is not None:
                        y_true.append(actual_v)
                        y_pred.append(pred_v)
                        y_conf.append(e.confidence)

        eval_run.labeled_count = len(y_true)
        perf_dict = evaluate_performance(
            model_type=model.model_type,
            total_predictions=len(events),
            y_true_raw=y_true,
            y_pred_raw=y_pred,
            confidences_raw=y_conf,
            primary_metric=cfg.perf_primary_metric,
            warning_threshold=cfg.perf_warning_threshold,
            critical_threshold=cfg.perf_critical_threshold,
            min_labeled_samples=min(10, cfg.min_sample_size),
        )
        db.add(
            PerformanceMetric(
                evaluation_run_id=eval_run.id,
                model_id=model.id,
                model_version_id=model_version.id,
                task_type=model.model_type,
                evaluated_count=perf_dict["evaluated_count"],
                total_predictions=perf_dict["total_predictions"],
                ground_truth_coverage=perf_dict["ground_truth_coverage"],
                status=perf_dict["status"],
                metrics_json=perf_dict["metrics"],
                confidence_intervals_json=perf_dict["confidence_intervals"],
                window_start=window_start,
                window_end=window_end,
            )
        )

        # 4. Data Quality Monitoring
        quality_dicts = evaluate_data_quality(
            events_features=features_list,
            feature_schema=model_version.feature_schema or {},
            baseline_profiles=baseline.feature_profiles if baseline else {},
            missing_warning=cfg.missing_rate_warning,
            missing_critical=cfg.missing_rate_critical,
            duplicate_attempts=int(dup_attempts),
            malformed_attempts=int(malformed_attempts),
        )
        for q in quality_dicts:
            db.add(
                DataQualityFinding(
                    evaluation_run_id=eval_run.id,
                    model_id=model.id,
                    **q,
                )
            )

        # 5. Operational Telemetry
        op_events = [
            {
                "timestamp": _ensure_aware(e.timestamp),
                "latency_ms": e.latency_ms,
                "ingestion_ms": e.ingestion_ms,
                "has_schema_error": e.has_schema_error,
            }
            for e in events
        ]
        operational_dict = evaluate_operational_metrics(
            events=op_events,
            window_start=window_start,
            window_end=window_end,
            failed_ingestion_count=int(malformed_attempts),
            p95_warning_ms=cfg.latency_p95_warning_ms,
            p95_critical_ms=cfg.latency_p95_critical_ms,
        )

        # 6. Historical persistence check for responsible retraining recommendations
        recent_runs = db.scalars(
            select(EvaluationRun)
            .where(
                EvaluationRun.model_id == model.id,
                EvaluationRun.status == "completed",
                EvaluationRun.id != eval_run.id,
            )
            .order_by(EvaluationRun.completed_at.desc())
            .limit(5)
        ).all()
        hist_drift_runs = sum(1 for r in recent_runs if (r.summary_json or {}).get("drifted_features_count", 0) > 0)
        hist_perf_runs = sum(
            1 for r in recent_runs if (r.summary_json or {}).get("performance_status") in ("warning", "critical")
        )

        recommendations = generate_recommendations(
            feature_drift_results=feature_drift_dicts,
            prediction_drift=pred_drift_dict,
            performance=perf_dict,
            quality_findings=quality_dicts,
            operational=operational_dict,
            historical_drift_runs_count=hist_drift_runs,
            historical_perf_degraded_runs=hist_perf_runs,
        )

        # Optional Evidently cross-check summary (non-blocking)
        evidently_summary = (
            run_evidently_drift_summary(baseline_df, current_df, list((baseline.feature_types or {}).keys()))
            if baseline_df is not None and baseline is not None and not current_df.empty
            else {"available": False, "engine": "modelwatch-scipy-core"}
        )

        # Overall health aggregation
        drifted_crit = sum(1 for f in feature_drift_dicts if f["status"] == "critical")
        drifted_warn = sum(1 for f in feature_drift_dicts if f["status"] == "warning")
        dq_crit = sum(1 for q in quality_dicts if q["severity"] == "critical")
        dq_warn = sum(1 for q in quality_dicts if q["severity"] == "warning")

        if len(events) < cfg.min_sample_size and dq_crit == 0:
            overall_health = "insufficient_data"
        elif (
            drifted_crit > 0
            or perf_dict["status"] == "critical"
            or dq_crit > 0
            or (pred_drift_dict and pred_drift_dict["status"] == "critical")
            or operational_dict["latency_status"] == "critical"
        ):
            overall_health = "critical"
        elif (
            drifted_warn > 0
            or perf_dict["status"] == "warning"
            or dq_warn > 0
            or (pred_drift_dict and pred_drift_dict["status"] == "warning")
            or operational_dict["latency_status"] == "warning"
        ):
            overall_health = "warning"
        else:
            overall_health = "healthy"

        max_psi = max((f["psi"] for f in feature_drift_dicts if f.get("psi") is not None), default=None)

        eval_run.overall_health = overall_health
        eval_run.status = "completed"
        eval_run.completed_at = datetime.now(timezone.utc)
        eval_run.duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
        eval_run.recommendations_json = recommendations
        eval_run.operational_json = operational_dict
        eval_run.summary_json = {
            "overall_health": overall_health,
            "sample_size": len(events),
            "labeled_count": len(y_true),
            "ground_truth_coverage": perf_dict["ground_truth_coverage"],
            "performance_status": perf_dict["status"],
            "performance_metrics": {k: v for k, v in perf_dict["metrics"].items() if isinstance(v, (int, float))},
            "drifted_features_count": drifted_crit + drifted_warn,
            "critical_drift_count": drifted_crit,
            "warning_drift_count": drifted_warn,
            "max_feature_psi": max_psi,
            "prediction_drift_status": pred_drift_dict["status"] if pred_drift_dict else "unavailable",
            "data_quality_findings_count": len(quality_dicts),
            "critical_quality_count": dq_crit,
            "serving_latency_p95_ms": operational_dict["serving_latency"]["p95_ms"],
            "evidently_crosscheck": evidently_summary,
        }

        model.current_health = overall_health

        # 7. Evaluate Alert Rules & Incidents
        evaluate_alert_rules(
            db=db,
            model=model,
            eval_run=eval_run,
            feature_drifts=feature_drift_dicts,
            prediction_drift=pred_drift_dict,
            performance=perf_dict,
            quality_findings=quality_dicts,
            operational=operational_dict,
        )

        db.commit()
        db.refresh(eval_run)
        return eval_run

    except Exception as exc:
        eval_run.status = "failed"
        eval_run.error_message = str(exc)
        eval_run.completed_at = datetime.now(timezone.utc)
        eval_run.duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
        db.commit()
        raise
