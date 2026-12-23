"""Model registry, version management, baseline uploads, and version comparison routes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.alerts.engine import create_default_alert_rules
from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import enforce_rate_limit, verify_api_key
from app.models.entities import (
    EvaluationRun,
    FeatureDriftResult,
    Incident,
    MLModel,
    ModelVersion,
    MonitoringConfig,
    PerformanceMetric,
    PredictionEvent,
    ReferenceDataset,
)
from app.monitoring.profiling import load_dataframe_from_path, profile_baseline_dataframe
from app.schemas.api import (
    BaselineOut,
    BaselineTypeOverrideRequest,
    ModelCreateRequest,
    ModelOut,
    ModelVersionCreateRequest,
    ModelVersionOut,
    MonitoringConfigSchema,
)
from app.services.ingestion_service import resolve_model, resolve_model_version, save_reference_baseline
from app.services.mlflow_service import log_model_version_to_mlflow

router = APIRouter(
    prefix="/models",
    tags=["models"],
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)


def _serialize_model(db: Session, model: MLModel) -> ModelOut:
    versions = sorted(model.versions, key=lambda v: v.created_at, reverse=True)
    active_v = next((v.version for v in versions if v.is_active), versions[0].version if versions else None)
    pred_count = db.scalar(select(func.count(PredictionEvent.id)).where(PredictionEvent.model_id == model.id)) or 0
    open_inc = (
        db.scalar(
            select(func.count(Incident.id)).where(
                Incident.model_id == model.id, Incident.status.in_(["open", "acknowledged"])
            )
        )
        or 0
    )
    last_eval = db.scalar(
        select(EvaluationRun.completed_at)
        .where(EvaluationRun.model_id == model.id, EvaluationRun.status == "completed")
        .order_by(EvaluationRun.completed_at.desc())
        .limit(1)
    )
    last_pred = db.scalar(
        select(PredictionEvent.timestamp)
        .where(PredictionEvent.model_id == model.id)
        .order_by(PredictionEvent.timestamp.desc())
        .limit(1)
    )
    return ModelOut(
        id=model.id,
        slug=model.slug,
        name=model.name,
        description=model.description,
        model_type=model.model_type,
        prediction_task=model.prediction_task,
        framework=model.framework,
        owner=model.owner,
        tags=model.tags or [],
        is_demo=model.is_demo,
        current_health=model.current_health,
        created_at=model.created_at,
        updated_at=model.updated_at,
        active_version=active_v,
        versions=[ModelVersionOut.model_validate(v) for v in versions],
        monitoring_config=MonitoringConfigSchema.model_validate(model.monitoring_config)
        if model.monitoring_config
        else None,
        prediction_count=int(pred_count),
        open_incident_count=int(open_inc),
        last_evaluation_at=last_eval,
        last_prediction_at=last_pred,
    )


@router.get("", response_model=list[ModelOut])
def list_models(
    search: str | None = Query(default=None),
    model_type: str | None = Query(default=None),
    health: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    stmt = select(MLModel).options(joinedload(MLModel.versions), joinedload(MLModel.monitoring_config))
    if model_type:
        stmt = stmt.where(MLModel.model_type == model_type)
    if health:
        stmt = stmt.where(MLModel.current_health == health)
    models = db.scalars(stmt.order_by(MLModel.created_at.desc())).unique().all()
    if search:
        q = search.lower()
        models = [m for m in models if q in m.name.lower() or q in m.slug.lower() or q in m.description.lower()]
    return [_serialize_model(db, m) for m in models]


@router.post("", response_model=ModelOut, status_code=status.HTTP_201_CREATED)
def register_model(payload: ModelCreateRequest, db: Session = Depends(get_db)):
    existing = db.scalar(select(MLModel).where(MLModel.slug == payload.slug))
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "MODEL_EXISTS", "message": f"Model with slug '{payload.slug}' already exists."},
        )

    model = MLModel(
        slug=payload.slug,
        name=payload.name,
        description=payload.description,
        model_type=payload.model_type,
        prediction_task=payload.prediction_task,
        framework=payload.framework,
        owner=payload.owner,
        tags=payload.tags,
        is_demo=False,
        current_health="unknown",
    )
    db.add(model)
    db.flush()

    mlflow_run_id = log_model_version_to_mlflow(
        experiment_name=f"modelwatch-{payload.slug}",
        run_name=f"{payload.slug}-v{payload.version}",
        params={"version": payload.version, "framework": payload.framework, "model_type": payload.model_type},
        metrics={},
        tags={"model_slug": payload.slug},
    )

    mv = ModelVersion(
        model_id=model.id,
        version=payload.version,
        status="active",
        deployed_at=payload.deployed_at or datetime.now(timezone.utc),
        feature_schema=payload.feature_schema,
        output_schema=payload.output_schema,
        mlflow_run_id=mlflow_run_id,
        mlflow_experiment_name=f"modelwatch-{payload.slug}",
        is_active=True,
    )
    db.add(mv)

    cfg_data = payload.monitoring_config.model_dump() if payload.monitoring_config else {}
    if not cfg_data.get("perf_primary_metric"):
        cfg_data["perf_primary_metric"] = "r2" if payload.model_type == "regression" else "f1"
    cfg = MonitoringConfig(model_id=model.id, **cfg_data)
    db.add(cfg)
    create_default_alert_rules(db, model)

    db.commit()
    db.refresh(model)
    return _serialize_model(db, model)


@router.get("/{model_id}", response_model=ModelOut)
def get_model(model_id: str, db: Session = Depends(get_db)):
    model = db.scalar(
        select(MLModel)
        .options(joinedload(MLModel.versions), joinedload(MLModel.monitoring_config))
        .where((MLModel.id == model_id) | (MLModel.slug == model_id))
    )
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    return _serialize_model(db, model)


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_model(model_id: str, db: Session = Depends(get_db)):
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    db.delete(model)
    db.commit()


@router.post("/{model_id}/versions", response_model=ModelVersionOut, status_code=status.HTTP_201_CREATED)
def create_model_version(model_id: str, payload: ModelVersionCreateRequest, db: Session = Depends(get_db)):
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})

    dup = db.scalar(
        select(ModelVersion).where(ModelVersion.model_id == model.id, ModelVersion.version == payload.version)
    )
    if dup:
        raise HTTPException(status_code=409, detail={"code": "VERSION_EXISTS", "message": "Version already exists."})

    if payload.set_active:
        for existing_v in db.scalars(select(ModelVersion).where(ModelVersion.model_id == model.id)).all():
            existing_v.is_active = False

    mlflow_run_id = payload.mlflow_run_id or log_model_version_to_mlflow(
        experiment_name=f"modelwatch-{model.slug}",
        run_name=f"{model.slug}-v{payload.version}",
        params={"version": payload.version, "framework": model.framework},
        metrics={k: float(v) for k, v in payload.training_metrics.items() if isinstance(v, (int, float))},
    )

    mv = ModelVersion(
        model_id=model.id,
        version=payload.version,
        status=payload.status,
        deployed_at=payload.deployed_at or datetime.now(timezone.utc),
        feature_schema=payload.feature_schema,
        output_schema=payload.output_schema,
        mlflow_run_id=mlflow_run_id,
        mlflow_experiment_name=f"modelwatch-{model.slug}",
        training_metrics=payload.training_metrics,
        is_active=payload.set_active,
    )
    db.add(mv)
    db.commit()
    db.refresh(mv)
    return ModelVersionOut.model_validate(mv)


@router.put("/{model_id}/config", response_model=MonitoringConfigSchema)
def update_monitoring_config(model_id: str, payload: MonitoringConfigSchema, db: Session = Depends(get_db)):
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})

    cfg = db.scalar(select(MonitoringConfig).where(MonitoringConfig.model_id == model.id))
    if not cfg:
        cfg = MonitoringConfig(model_id=model.id)
        db.add(cfg)

    for field, value in payload.model_dump().items():
        setattr(cfg, field, value)

    db.commit()
    db.refresh(cfg)
    return MonitoringConfigSchema.model_validate(cfg)


@router.get("/{model_id}/baselines", response_model=list[BaselineOut])
def list_baselines(model_id: str, db: Session = Depends(get_db)):
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    rows = db.scalars(
        select(ReferenceDataset)
        .where(ReferenceDataset.model_id == model.id)
        .order_by(ReferenceDataset.is_active.desc(), ReferenceDataset.created_at.desc())
    ).all()
    return [BaselineOut.model_validate(r) for r in rows]


@router.post("/{model_id}/baselines", response_model=BaselineOut, status_code=status.HTTP_201_CREATED)
async def upload_baseline(
    model_id: str,
    file: UploadFile = File(...),
    name: str = Form(default="Reference Baseline"),
    model_version: str | None = Form(default=None),
    notes: str = Form(default=""),
    type_overrides_json: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    mv = resolve_model_version(db, model, model_version)
    if not mv:
        raise HTTPException(status_code=404, detail={"code": "VERSION_NOT_FOUND", "message": "Model version not found."})

    filename = file.filename or "baseline.csv"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "csv"
    if ext not in ("csv", "parquet", "pq", "json"):
        raise HTTPException(
            status_code=400,
            detail={"code": "UNSUPPORTED_FORMAT", "message": "Supported formats: CSV, Parquet, JSON."},
        )

    settings = get_settings()
    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail={"code": "FILE_TOO_LARGE", "message": f"Baseline file exceeds {settings.max_upload_mb} MB limit."},
        )

    overrides = None
    if type_overrides_json:
        try:
            overrides = json.loads(type_overrides_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail={"code": "INVALID_JSON", "message": str(exc)})

    try:
        baseline = save_reference_baseline(
            db=db,
            model=model,
            model_version=mv,
            name=name,
            file_bytes=content,
            source_format=ext,
            notes=notes,
            type_overrides=overrides,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "INVALID_BASELINE", "message": str(exc)})

    return BaselineOut.model_validate(baseline)


@router.patch("/{model_id}/baselines/{baseline_id}/types", response_model=BaselineOut)
def override_baseline_types(
    model_id: str,
    baseline_id: str,
    payload: BaselineTypeOverrideRequest,
    db: Session = Depends(get_db),
):
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    baseline = db.get(ReferenceDataset, baseline_id)
    if not baseline or baseline.model_id != model.id:
        raise HTTPException(status_code=404, detail={"code": "BASELINE_NOT_FOUND", "message": "Baseline not found."})

    df = load_dataframe_from_path(baseline.file_path, baseline.source_format)
    updated_types = dict(baseline.feature_types or {})
    for col, ftype in payload.feature_types.items():
        if col in df.columns:
            updated_types[col] = ftype

    feature_profiles, pred_profile = profile_baseline_dataframe(df, updated_types, model.model_type)
    baseline.feature_types = updated_types
    baseline.feature_profiles = feature_profiles
    baseline.prediction_profile = pred_profile
    db.commit()
    db.refresh(baseline)
    return BaselineOut.model_validate(baseline)


@router.get("/{model_id}/compare")
def compare_model_versions(
    model_id: str,
    compare_with_model_id: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Compare compatible model versions (or two compatible models) side-by-side."""
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})

    entries: list[tuple[MLModel, ModelVersion]] = []
    if compare_with_model_id:
        other = resolve_model(db, compare_with_model_id)
        if not other:
            raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Comparison model not found."})
        if other.model_type != model.model_type:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "INCOMPATIBLE_TASKS",
                    "message": f"Cannot compare '{model.model_type}' with '{other.model_type}'. Compare compatible tasks only.",
                },
            )
        mv_a = resolve_model_version(db, model, None)
        mv_b = resolve_model_version(db, other, None)
        if mv_a:
            entries.append((model, mv_a))
        if mv_b:
            entries.append((other, mv_b))
    else:
        versions = db.scalars(
            select(ModelVersion)
            .where(ModelVersion.model_id == model.id)
            .order_by(ModelVersion.deployed_at.asc())
        ).all()
        entries = [(model, v) for v in versions]

    comparisons = []
    for m, mv in entries:
        latest_run = db.scalar(
            select(EvaluationRun)
            .where(
                EvaluationRun.model_id == m.id,
                EvaluationRun.model_version_id == mv.id,
                EvaluationRun.status == "completed",
            )
            .order_by(EvaluationRun.completed_at.desc())
            .limit(1)
        )
        perf = (
            db.scalar(
                select(PerformanceMetric).where(PerformanceMetric.evaluation_run_id == latest_run.id)
            )
            if latest_run
            else None
        )
        drifts = (
            db.scalars(
                select(FeatureDriftResult).where(FeatureDriftResult.evaluation_run_id == latest_run.id)
            ).all()
            if latest_run
            else []
        )
        pred_count = db.scalar(
            select(func.count(PredictionEvent.id)).where(PredictionEvent.model_version_id == mv.id)
        ) or 0

        comparisons.append(
            {
                "model_slug": m.slug,
                "model_name": m.name,
                "model_type": m.model_type,
                "version_id": mv.id,
                "version": mv.version,
                "status": mv.status,
                "is_active": mv.is_active,
                "deployed_at": mv.deployed_at.isoformat(),
                "mlflow_run_id": mv.mlflow_run_id,
                "mlflow_experiment_name": mv.mlflow_experiment_name,
                "baseline_training_metrics": mv.training_metrics or {},
                "production_predictions": int(pred_count),
                "latest_evaluation_at": latest_run.completed_at.isoformat() if latest_run and latest_run.completed_at else None,
                "overall_health": latest_run.overall_health if latest_run else "unknown",
                "production_performance": {
                    "status": perf.status if perf else "unavailable",
                    "evaluated_count": perf.evaluated_count if perf else 0,
                    "ground_truth_coverage": perf.ground_truth_coverage if perf else 0.0,
                    "metrics": {
                        k: v for k, v in (perf.metrics_json or {}).items() if isinstance(v, (int, float))
                    }
                    if perf
                    else {},
                },
                "drift_summary": {
                    "drifted_features": sum(1 for d in drifts if d.status in ("warning", "critical")),
                    "max_psi": max((d.psi for d in drifts if d.psi is not None), default=None),
                    "feature_psi": {d.feature_name: d.psi for d in drifts if d.psi is not None},
                },
                "operational": {
                    "serving_p50_ms": (latest_run.operational_json or {}).get("serving_latency", {}).get("p50_ms")
                    if latest_run
                    else None,
                    "serving_p95_ms": (latest_run.operational_json or {}).get("serving_latency", {}).get("p95_ms")
                    if latest_run
                    else None,
                },
            }
        )

    return {
        "task_type": model.model_type,
        "note": "Newer deployment dates do not imply superior performance. Evaluate verified ground-truth metrics, calibration, drift exposure, and latency together.",
        "versions": comparisons,
    }
