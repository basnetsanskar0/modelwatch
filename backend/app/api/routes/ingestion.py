"""Prediction event ingestion, Prediction Explorer query, and delayed ground-truth submission routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.core.database import get_db
from app.core.security import enforce_rate_limit, verify_api_key
from app.models.entities import MLModel, ModelVersion, PredictionEvent
from app.schemas.api import (
    GroundTruthBatchIn,
    GroundTruthIn,
    GroundTruthIngestionResult,
    PredictionBatchIn,
    PredictionEventIn,
    PredictionEventOut,
    PredictionIngestionResult,
)
from app.services.ingestion_service import (
    ingest_ground_truth_outcomes,
    ingest_prediction_events,
    resolve_model,
)

router = APIRouter(
    tags=["ingestion"],
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)


@router.post("/predictions", response_model=PredictionIngestionResult, status_code=status.HTTP_201_CREATED)
def ingest_single_prediction(payload: PredictionEventIn, db: Session = Depends(get_db)):
    return ingest_prediction_events(db, [payload])


@router.post("/predictions/batch", response_model=PredictionIngestionResult, status_code=status.HTTP_201_CREATED)
def ingest_batch_predictions(payload: PredictionBatchIn, db: Session = Depends(get_db)):
    return ingest_prediction_events(db, payload.events)


@router.post("/ground-truth", response_model=GroundTruthIngestionResult, status_code=status.HTTP_201_CREATED)
def submit_single_ground_truth(payload: GroundTruthIn, db: Session = Depends(get_db)):
    return ingest_ground_truth_outcomes(db, [payload])


@router.post("/ground-truth/batch", response_model=GroundTruthIngestionResult, status_code=status.HTTP_201_CREATED)
def submit_batch_ground_truth(payload: GroundTruthBatchIn, db: Session = Depends(get_db)):
    return ingest_ground_truth_outcomes(db, payload.outcomes)


@router.get("/predictions")
def list_predictions(
    model_id: str | None = Query(default=None),
    version: str | None = Query(default=None),
    scenario: str | None = Query(default=None),
    schema_errors_only: bool = Query(default=False),
    labeled_only: bool = Query(default=False),
    search: str | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    stmt = select(PredictionEvent).options(joinedload(PredictionEvent.ground_truth))
    count_stmt = select(func.count(PredictionEvent.id))

    if model_id:
        m = resolve_model(db, model_id)
        if not m:
            return {"items": [], "total": 0, "page": page, "page_size": page_size}
        stmt = stmt.where(PredictionEvent.model_id == m.id)
        count_stmt = count_stmt.where(PredictionEvent.model_id == m.id)
        if version:
            mv = db.scalar(
                select(ModelVersion).where(ModelVersion.model_id == m.id, ModelVersion.version == version)
            )
            if mv:
                stmt = stmt.where(PredictionEvent.model_version_id == mv.id)
                count_stmt = count_stmt.where(PredictionEvent.model_version_id == mv.id)

    if scenario:
        stmt = stmt.where(PredictionEvent.scenario_tag == scenario)
        count_stmt = count_stmt.where(PredictionEvent.scenario_tag == scenario)
    if schema_errors_only:
        stmt = stmt.where(PredictionEvent.has_schema_error.is_(True))
        count_stmt = count_stmt.where(PredictionEvent.has_schema_error.is_(True))
    if labeled_only:
        stmt = stmt.where(PredictionEvent.ground_truth.has())
        count_stmt = count_stmt.where(PredictionEvent.ground_truth.has())
    if search:
        stmt = stmt.where(PredictionEvent.prediction_id.ilike(f"%{search}%"))
        count_stmt = count_stmt.where(PredictionEvent.prediction_id.ilike(f"%{search}%"))

    total = int(db.scalar(count_stmt) or 0)
    rows = db.scalars(
        stmt.order_by(PredictionEvent.timestamp.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()

    model_map = {m.id: m.slug for m in db.scalars(select(MLModel)).all()}
    version_map = {v.id: v.version for v in db.scalars(select(ModelVersion)).all()}

    items = [
        PredictionEventOut(
            id=ev.id,
            model_id=ev.model_id,
            model_slug=model_map.get(ev.model_id),
            model_version=version_map.get(ev.model_version_id),
            prediction_id=ev.prediction_id,
            timestamp=ev.timestamp,
            features=ev.features or {},
            prediction=ev.prediction,
            prediction_label=ev.prediction_label,
            confidence=ev.confidence,
            latency_ms=ev.latency_ms,
            ingestion_ms=ev.ingestion_ms,
            is_simulated=ev.is_simulated,
            scenario_tag=ev.scenario_tag,
            has_schema_error=ev.has_schema_error,
            validation_errors=ev.validation_errors or [],
            actual_value=ev.ground_truth.actual_value if ev.ground_truth else None,
            actual_label=ev.ground_truth.actual_label if ev.ground_truth else None,
            label_timestamp=ev.ground_truth.label_timestamp if ev.ground_truth else None,
        ).model_dump()
        for ev in rows
    ]

    return {"items": items, "total": total, "page": page, "page_size": page_size}


@router.get("/predictions/{event_id}", response_model=PredictionEventOut)
def get_prediction_detail(event_id: str, db: Session = Depends(get_db)):
    ev = db.scalar(
        select(PredictionEvent)
        .options(joinedload(PredictionEvent.ground_truth))
        .where((PredictionEvent.id == event_id) | (PredictionEvent.prediction_id == event_id))
    )
    if not ev:
        raise HTTPException(status_code=404, detail={"code": "PREDICTION_NOT_FOUND", "message": "Prediction not found."})
    m = db.get(MLModel, ev.model_id)
    mv = db.get(ModelVersion, ev.model_version_id)
    return PredictionEventOut(
        id=ev.id,
        model_id=ev.model_id,
        model_slug=m.slug if m else None,
        model_version=mv.version if mv else None,
        prediction_id=ev.prediction_id,
        timestamp=ev.timestamp,
        features=ev.features or {},
        prediction=ev.prediction,
        prediction_label=ev.prediction_label,
        confidence=ev.confidence,
        latency_ms=ev.latency_ms,
        ingestion_ms=ev.ingestion_ms,
        is_simulated=ev.is_simulated,
        scenario_tag=ev.scenario_tag,
        has_schema_error=ev.has_schema_error,
        validation_errors=ev.validation_errors or [],
        actual_value=ev.ground_truth.actual_value if ev.ground_truth else None,
        actual_label=ev.ground_truth.actual_label if ev.ground_truth else None,
        label_timestamp=ev.ground_truth.label_timestamp if ev.ground_truth else None,
    )
