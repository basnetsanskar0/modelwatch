"""Monitoring evaluations, drift explorer, SHAP explainability, DataDoctor export, and overview dashboard routes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import enforce_rate_limit, verify_api_key
from app.explainability.shap_explainer import compute_global_explanations, compute_local_explanation
from app.models.entities import (
    BackgroundJob,
    DataQualityFinding,
    EvaluationRun,
    FeatureDriftResult,
    Incident,
    MLModel,
    ModelVersion,
    PerformanceMetric,
    PredictionDriftResult,
    PredictionEvent,
    ReferenceDataset,
)
from app.monitoring.profiling import load_dataframe_from_path
from app.schemas.api import EvaluationTriggerRequest
from app.services.ingestion_service import resolve_model, resolve_model_version
from app.services.monitoring_service import run_monitoring_evaluation
from app.workers.tasks import execute_evaluation_job, run_evaluation_task

router = APIRouter(
    tags=["monitoring"],
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)


@router.get("/dashboard/overview")
def get_dashboard_overview(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Command center summary — every metric is computed directly from persisted DB state."""
    models = db.scalars(select(MLModel).order_by(MLModel.created_at.asc())).all()
    total_models = len(models)
    models_with_issues = sum(1 for m in models if m.current_health in ("warning", "critical"))

    now = datetime.now(timezone.utc)
    since_24h = now - timedelta(hours=24)
    total_predictions = int(db.scalar(select(func.count(PredictionEvent.id))) or 0)
    predictions_24h = int(
        db.scalar(select(func.count(PredictionEvent.id)).where(PredictionEvent.timestamp >= since_24h)) or 0
    )

    open_incidents = db.scalars(
        select(Incident)
        .where(Incident.status.in_(["open", "acknowledged"]))
        .order_by(Incident.created_at.desc())
        .limit(20)
    ).all()
    critical_incidents = sum(1 for i in open_incidents if i.severity == "critical")

    model_map = {m.id: m for m in models}

    # Build rich model health cards with latest evaluation metrics & trend sparkline
    model_summaries = []
    for m in models:
        mv = resolve_model_version(db, m, None)
        runs = db.scalars(
            select(EvaluationRun)
            .where(EvaluationRun.model_id == m.id, EvaluationRun.status == "completed")
            .order_by(EvaluationRun.completed_at.desc())
            .limit(8)
        ).all()
        latest_run = runs[0] if runs else None
        pred_cnt = int(
            db.scalar(select(func.count(PredictionEvent.id)).where(PredictionEvent.model_id == m.id)) or 0
        )
        m_open_inc = sum(1 for i in open_incidents if i.model_id == m.id)

        sparkline = [
            {
                "at": r.completed_at.isoformat() if r.completed_at else r.started_at.isoformat(),
                "max_psi": (r.summary_json or {}).get("max_feature_psi") or 0.0,
                "health": r.overall_health,
            }
            for r in reversed(runs)
        ]

        model_summaries.append(
            {
                "id": m.id,
                "slug": m.slug,
                "name": m.name,
                "model_type": m.model_type,
                "framework": m.framework,
                "owner": m.owner,
                "is_demo": m.is_demo,
                "active_version": mv.version if mv else None,
                "health": m.current_health,
                "prediction_count": pred_cnt,
                "open_incidents": m_open_inc,
                "last_evaluation_at": latest_run.completed_at.isoformat() if latest_run and latest_run.completed_at else None,
                "summary": latest_run.summary_json if latest_run else {},
                "sparkline": sparkline,
            }
        )

    # Recent drift events (features with warning or critical status from latest evaluations)
    recent_drifts = db.scalars(
        select(FeatureDriftResult)
        .where(FeatureDriftResult.status.in_(["warning", "critical"]))
        .order_by(FeatureDriftResult.computed_at.desc())
        .limit(12)
    ).all()

    drift_events = [
        {
            "id": d.id,
            "model_id": d.model_id,
            "model_slug": model_map[d.model_id].slug if d.model_id in model_map else None,
            "model_name": model_map[d.model_id].name if d.model_id in model_map else None,
            "feature_name": d.feature_name,
            "feature_type": d.feature_type,
            "psi": d.psi,
            "js_divergence": d.js_divergence,
            "adjusted_p_value": d.adjusted_p_value,
            "status": d.status,
            "sample_size": d.sample_size,
            "computed_at": d.computed_at.isoformat(),
        }
        for d in recent_drifts
    ]

    # Recent monitoring activity (evaluation runs)
    recent_runs = db.scalars(
        select(EvaluationRun).order_by(EvaluationRun.started_at.desc()).limit(10)
    ).all()
    activity = [
        {
            "id": r.id,
            "model_id": r.model_id,
            "model_slug": model_map[r.model_id].slug if r.model_id in model_map else None,
            "model_name": model_map[r.model_id].name if r.model_id in model_map else None,
            "trigger_type": r.trigger_type,
            "status": r.status,
            "overall_health": r.overall_health,
            "sample_size": r.sample_size,
            "labeled_count": r.labeled_count,
            "duration_ms": r.duration_ms,
            "started_at": r.started_at.isoformat(),
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
        }
        for r in recent_runs
    ]

    active_alerts = [
        {
            "id": inc.id,
            "model_id": inc.model_id,
            "model_slug": model_map[inc.model_id].slug if inc.model_id in model_map else None,
            "model_name": model_map[inc.model_id].name if inc.model_id in model_map else None,
            "title": inc.title,
            "severity": inc.severity,
            "status": inc.status,
            "observed_value": inc.observed_value,
            "threshold_value": inc.threshold_value,
            "occurrence_count": inc.occurrence_count,
            "created_at": inc.created_at.isoformat(),
        }
        for inc in open_incidents[:10]
    ]

    # Aggregated hourly prediction volume across all models (last 48h)
    recent_events = db.execute(
        select(PredictionEvent.timestamp, PredictionEvent.latency_ms, PredictionEvent.has_schema_error)
        .where(PredictionEvent.timestamp >= now - timedelta(hours=72))
        .order_by(PredictionEvent.timestamp.asc())
    ).all()
    vol_buckets: dict[str, dict[str, Any]] = {}
    for ts, lat, err in recent_events:
        key = ts.strftime("%m-%d %H:00")
        b = vol_buckets.setdefault(key, {"bucket": key, "volume": 0, "errors": 0, "lat_sum": 0.0, "lat_cnt": 0})
        b["volume"] += 1
        if err:
            b["errors"] += 1
        if lat is not None:
            b["lat_sum"] += float(lat)
            b["lat_cnt"] += 1
    volume_series = [
        {
            "bucket": b["bucket"],
            "volume": b["volume"],
            "errors": b["errors"],
            "avg_latency_ms": round(b["lat_sum"] / b["lat_cnt"], 1) if b["lat_cnt"] else None,
        }
        for b in list(vol_buckets.values())[-24:]
    ]

    return {
        "kpis": {
            "registered_models": total_models,
            "models_with_issues": models_with_issues,
            "healthy_models": sum(1 for m in models if m.current_health == "healthy"),
            "total_predictions": total_predictions,
            "predictions_24h": predictions_24h,
            "open_incidents": len(open_incidents),
            "critical_incidents": critical_incidents,
        },
        "models": model_summaries,
        "recent_drift_events": drift_events,
        "active_alerts": active_alerts,
        "recent_activity": activity,
        "volume_series": volume_series,
    }


@router.post("/models/{model_id}/evaluate")
def trigger_evaluation(
    model_id: str,
    payload: EvaluationTriggerRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    mv = resolve_model_version(db, model, payload.model_version)
    if not mv:
        raise HTTPException(status_code=404, detail={"code": "VERSION_NOT_FOUND", "message": "Version not found."})

    if payload.run_async:
        job = BackgroundJob(
            job_type="monitoring_evaluation",
            model_id=model.id,
            status="queued",
            payload_json={"model_version": mv.version, "window_hours": payload.window_hours},
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        settings = get_settings()
        if not settings.celery_eager:
            run_evaluation_task.delay(job.id, model.id, mv.version, payload.window_hours)
        else:
            background_tasks.add_task(execute_evaluation_job, job.id, model.id, mv.version, payload.window_hours)
        return {"status": "queued", "job_id": job.id, "model_slug": model.slug}

    run = run_monitoring_evaluation(
        db=db,
        model=model,
        model_version=mv,
        window_hours=payload.window_hours,
        trigger_type="manual",
    )
    return {
        "status": "completed",
        "evaluation_run_id": run.id,
        "overall_health": run.overall_health,
        "sample_size": run.sample_size,
        "labeled_count": run.labeled_count,
        "duration_ms": run.duration_ms,
        "summary": run.summary_json,
    }


@router.get("/models/{model_id}/monitoring/latest")
def get_latest_monitoring(
    model_id: str,
    version: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})

    stmt = select(EvaluationRun).where(
        EvaluationRun.model_id == model.id, EvaluationRun.status == "completed"
    )
    if version:
        mv = resolve_model_version(db, model, version)
        if mv:
            stmt = stmt.where(EvaluationRun.model_version_id == mv.id)

    run = db.scalar(stmt.order_by(EvaluationRun.completed_at.desc()).limit(1))
    if not run:
        return {
            "has_evaluation": False,
            "model_slug": model.slug,
            "overall_health": model.current_health,
            "feature_drifts": [],
            "prediction_drift": None,
            "performance": {"status": "unavailable", "evaluated_count": 0, "ground_truth_coverage": 0.0, "metrics": {}},
            "data_quality": [],
            "operational": {},
            "recommendations": [],
        }

    f_drifts = db.scalars(
        select(FeatureDriftResult)
        .where(FeatureDriftResult.evaluation_run_id == run.id)
        .order_by(FeatureDriftResult.psi.desc().nullslast())
    ).all()
    p_drift = db.scalar(
        select(PredictionDriftResult).where(PredictionDriftResult.evaluation_run_id == run.id)
    )
    perf = db.scalar(
        select(PerformanceMetric).where(PerformanceMetric.evaluation_run_id == run.id)
    )
    dq = db.scalars(
        select(DataQualityFinding).where(DataQualityFinding.evaluation_run_id == run.id)
    ).all()

    return {
        "has_evaluation": True,
        "evaluation_run": {
            "id": run.id,
            "model_version_id": run.model_version_id,
            "reference_dataset_id": run.reference_dataset_id,
            "trigger_type": run.trigger_type,
            "window_start": run.window_start.isoformat(),
            "window_end": run.window_end.isoformat(),
            "sample_size": run.sample_size,
            "labeled_count": run.labeled_count,
            "overall_health": run.overall_health,
            "duration_ms": run.duration_ms,
            "completed_at": run.completed_at.isoformat() if run.completed_at else None,
            "summary": run.summary_json,
        },
        "feature_drifts": [
            {
                "id": d.id,
                "feature_name": d.feature_name,
                "feature_type": d.feature_type,
                "method": d.method,
                "statistic": d.statistic,
                "p_value": d.p_value,
                "adjusted_p_value": d.adjusted_p_value,
                "psi": d.psi,
                "js_divergence": d.js_divergence,
                "wasserstein": d.wasserstein,
                "threshold": d.threshold,
                "sample_size": d.sample_size,
                "baseline_sample_size": d.baseline_sample_size,
                "statistically_significant": d.statistically_significant,
                "practically_significant": d.practically_significant,
                "status": d.status,
                "baseline_dist": d.baseline_dist,
                "current_dist": d.current_dist,
                "explanation": d.explanation,
            }
            for d in f_drifts
        ],
        "prediction_drift": {
            "method": p_drift.method,
            "statistic": p_drift.statistic,
            "p_value": p_drift.p_value,
            "psi": p_drift.psi,
            "js_divergence": p_drift.js_divergence,
            "positive_rate_baseline": p_drift.positive_rate_baseline,
            "positive_rate_current": p_drift.positive_rate_current,
            "mean_confidence_baseline": p_drift.mean_confidence_baseline,
            "mean_confidence_current": p_drift.mean_confidence_current,
            "low_confidence_rate": p_drift.low_confidence_rate,
            "baseline_dist": p_drift.baseline_dist,
            "current_dist": p_drift.current_dist,
            "confidence_dist": p_drift.confidence_dist,
            "status": p_drift.status,
            "explanation": p_drift.explanation,
        }
        if p_drift
        else None,
        "performance": {
            "status": perf.status,
            "task_type": perf.task_type,
            "evaluated_count": perf.evaluated_count,
            "total_predictions": perf.total_predictions,
            "ground_truth_coverage": perf.ground_truth_coverage,
            "metrics": perf.metrics_json,
            "confidence_intervals": perf.confidence_intervals_json,
            "window_start": perf.window_start.isoformat(),
            "window_end": perf.window_end.isoformat(),
            "computed_at": perf.computed_at.isoformat(),
        }
        if perf
        else {"status": "unavailable", "evaluated_count": 0, "ground_truth_coverage": 0.0, "metrics": {}},
        "data_quality": [
            {
                "id": q.id,
                "check_type": q.check_type,
                "feature_name": q.feature_name,
                "severity": q.severity,
                "affected_count": q.affected_count,
                "total_count": q.total_count,
                "affected_rate": q.affected_rate,
                "sample_details": q.sample_details,
                "recommendation": q.recommendation,
                "datadoctor_code": q.datadoctor_code,
            }
            for q in dq
        ],
        "operational": run.operational_json or {},
        "recommendations": run.recommendations_json or [],
    }


@router.get("/models/{model_id}/monitoring/history")
def get_monitoring_history(
    model_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})

    runs = db.scalars(
        select(EvaluationRun)
        .where(EvaluationRun.model_id == model.id, EvaluationRun.status == "completed")
        .order_by(EvaluationRun.completed_at.desc())
        .limit(limit)
    ).all()
    runs = list(reversed(runs))
    run_ids = [r.id for r in runs]

    perf_rows = (
        db.scalars(select(PerformanceMetric).where(PerformanceMetric.evaluation_run_id.in_(run_ids))).all()
        if run_ids
        else []
    )
    perf_by_run = {p.evaluation_run_id: p for p in perf_rows}

    drift_rows = (
        db.scalars(select(FeatureDriftResult).where(FeatureDriftResult.evaluation_run_id.in_(run_ids))).all()
        if run_ids
        else []
    )
    drift_by_run: dict[str, list[FeatureDriftResult]] = {}
    for d in drift_rows:
        drift_by_run.setdefault(d.evaluation_run_id, []).append(d)

    history = []
    for r in runs:
        p = perf_by_run.get(r.id)
        d_list = drift_by_run.get(r.id, [])
        history.append(
            {
                "evaluation_run_id": r.id,
                "timestamp": (r.completed_at or r.started_at).isoformat(),
                "overall_health": r.overall_health,
                "sample_size": r.sample_size,
                "labeled_count": r.labeled_count,
                "max_psi": (r.summary_json or {}).get("max_feature_psi"),
                "drifted_features_count": (r.summary_json or {}).get("drifted_features_count", 0),
                "serving_p95_ms": (r.summary_json or {}).get("serving_latency_p95_ms"),
                "performance_status": p.status if p else "unavailable",
                "performance_metrics": {
                    k: v for k, v in (p.metrics_json or {}).items() if isinstance(v, (int, float))
                }
                if p
                else {},
                "feature_psi": {d.feature_name: d.psi for d in d_list if d.psi is not None},
            }
        )

    return {"model_slug": model.slug, "model_type": model.model_type, "history": history}


@router.get("/drift/explorer")
def get_drift_explorer(
    model_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Cross-model or model-scoped feature drift heatmap & latest feature comparisons."""
    models = (
        [resolve_model(db, model_id)]
        if model_id
        else db.scalars(select(MLModel).order_by(MLModel.name.asc())).all()
    )
    models = [m for m in models if m is not None]

    heatmap_rows = []
    for m in models:
        latest_run = db.scalar(
            select(EvaluationRun)
            .where(EvaluationRun.model_id == m.id, EvaluationRun.status == "completed")
            .order_by(EvaluationRun.completed_at.desc())
            .limit(1)
        )
        if not latest_run:
            continue
        drifts = db.scalars(
            select(FeatureDriftResult)
            .where(FeatureDriftResult.evaluation_run_id == latest_run.id)
            .order_by(FeatureDriftResult.psi.desc().nullslast())
        ).all()
        for d in drifts:
            heatmap_rows.append(
                {
                    "model_id": m.id,
                    "model_slug": m.slug,
                    "model_name": m.name,
                    "feature_name": d.feature_name,
                    "feature_type": d.feature_type,
                    "method": d.method,
                    "psi": d.psi,
                    "js_divergence": d.js_divergence,
                    "wasserstein": d.wasserstein,
                    "p_value": d.p_value,
                    "adjusted_p_value": d.adjusted_p_value,
                    "threshold": d.threshold,
                    "sample_size": d.sample_size,
                    "baseline_sample_size": d.baseline_sample_size,
                    "statistically_significant": d.statistically_significant,
                    "practically_significant": d.practically_significant,
                    "status": d.status,
                    "baseline_dist": d.baseline_dist,
                    "current_dist": d.current_dist,
                    "explanation": d.explanation,
                    "computed_at": d.computed_at.isoformat(),
                }
            )

    return {"features": heatmap_rows}


@router.get("/models/{model_id}/explainability/global")
def get_global_explainability(
    model_id: str,
    version: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    mv = resolve_model_version(db, model, version)
    if not mv:
        raise HTTPException(status_code=404, detail={"code": "VERSION_NOT_FOUND", "message": "Version not found."})

    events = db.scalars(
        select(PredictionEvent)
        .where(PredictionEvent.model_id == model.id, PredictionEvent.model_version_id == mv.id)
        .order_by(PredictionEvent.timestamp.desc())
        .limit(200)
    ).all()

    latest_run = db.scalar(
        select(EvaluationRun)
        .where(EvaluationRun.model_id == model.id, EvaluationRun.status == "completed")
        .order_by(EvaluationRun.completed_at.desc())
        .limit(1)
    )
    drift_map = {}
    if latest_run:
        for d in db.scalars(select(FeatureDriftResult).where(FeatureDriftResult.evaluation_run_id == latest_run.id)).all():
            if d.psi is not None:
                drift_map[d.feature_name] = d.psi

    sample_df = pd.DataFrame([e.features or {} for e in events]) if events else pd.DataFrame()
    pred_series = pd.Series([e.prediction for e in events]) if events else None
    feature_cols = list((mv.feature_schema or {}).keys()) or list(sample_df.columns)

    return compute_global_explanations(
        artifact_path=mv.artifact_path,
        feature_columns=feature_cols,
        sample_df=sample_df,
        prediction_series=pred_series,
        feature_drift_map=drift_map,
    )


@router.get("/predictions/{event_id}/explain")
def explain_single_prediction(event_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    ev = db.scalar(
        select(PredictionEvent).where(
            (PredictionEvent.id == event_id) | (PredictionEvent.prediction_id == event_id)
        )
    )
    if not ev:
        raise HTTPException(status_code=404, detail={"code": "PREDICTION_NOT_FOUND", "message": "Prediction not found."})
    mv = db.get(ModelVersion, ev.model_version_id)
    if not mv:
        raise HTTPException(status_code=404, detail={"code": "VERSION_NOT_FOUND", "message": "Version not found."})

    baseline = db.scalar(
        select(ReferenceDataset)
        .where(ReferenceDataset.model_version_id == mv.id, ReferenceDataset.is_active.is_(True))
        .limit(1)
    )
    bg_df = None
    if baseline:
        try:
            bg_df = load_dataframe_from_path(baseline.file_path, baseline.source_format)
        except Exception:
            bg_df = None

    feature_cols = list((mv.feature_schema or {}).keys()) or list((ev.features or {}).keys())
    return compute_local_explanation(
        artifact_path=mv.artifact_path,
        feature_columns=feature_cols,
        input_features=ev.features or {},
        background_df=bg_df,
        prediction_value=ev.prediction_label if ev.prediction_label is not None else ev.prediction,
        confidence=ev.confidence,
    )


@router.get("/models/{model_id}/quality/datadoctor-export")
def export_datadoctor_findings(model_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Export data quality findings in a DataDoctor-compatible diagnostic report format."""
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    latest_run = db.scalar(
        select(EvaluationRun)
        .where(EvaluationRun.model_id == model.id, EvaluationRun.status == "completed")
        .order_by(EvaluationRun.completed_at.desc())
        .limit(1)
    )
    findings = (
        db.scalars(select(DataQualityFinding).where(DataQualityFinding.evaluation_run_id == latest_run.id)).all()
        if latest_run
        else []
    )
    return {
        "schema_version": "datadoctor-bridge/1.0",
        "source": "modelwatch",
        "dataset_id": f"modelwatch:{model.slug}",
        "evaluation_run_id": latest_run.id if latest_run else None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "issues": [
            {
                "code": f.datadoctor_code,
                "check_type": f.check_type,
                "column": f.feature_name,
                "severity": f.severity,
                "affected_rows": f.affected_count,
                "total_rows": f.total_count,
                "affected_ratio": f.affected_rate,
                "details": f.sample_details,
                "suggested_fix": f.recommendation,
            }
            for f in findings
        ],
    }


@router.get("/jobs")
def list_background_jobs(limit: int = Query(default=20, ge=1, le=100), db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    jobs = db.scalars(select(BackgroundJob).order_by(BackgroundJob.created_at.desc()).limit(limit)).all()
    return [
        {
            "id": j.id,
            "job_type": j.job_type,
            "model_id": j.model_id,
            "status": j.status,
            "payload": j.payload_json,
            "result": j.result_json,
            "error_message": j.error_message,
            "created_at": j.created_at.isoformat(),
            "started_at": j.started_at.isoformat() if j.started_at else None,
            "completed_at": j.completed_at.isoformat() if j.completed_at else None,
        }
        for j in jobs
    ]
