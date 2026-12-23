"""Core prediction ingestion, ground-truth matching, and baseline storage service."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.entities import (
    GroundTruthOutcome,
    IngestionFailure,
    MLModel,
    ModelVersion,
    PredictionEvent,
    ReferenceDataset,
)
from app.monitoring.profiling import (
    infer_feature_types,
    load_dataframe_from_bytes,
    profile_baseline_dataframe,
)
from app.monitoring.quality import validate_single_event_features
from app.schemas.api import (
    GroundTruthIn,
    GroundTruthIngestionResult,
    PredictionEventIn,
    PredictionIngestionResult,
)


def resolve_model(db: Session, model_id_or_slug: str) -> MLModel | None:
    model = db.scalar(
        select(MLModel).where((MLModel.id == model_id_or_slug) | (MLModel.slug == model_id_or_slug))
    )
    return model


def resolve_model_version(db: Session, model: MLModel, version_str: str | None) -> ModelVersion | None:
    if version_str:
        mv = db.scalar(
            select(ModelVersion).where(
                ModelVersion.model_id == model.id, ModelVersion.version == version_str
            )
        )
        if mv:
            return mv
    return db.scalar(
        select(ModelVersion)
        .where(ModelVersion.model_id == model.id)
        .order_by(ModelVersion.is_active.desc(), ModelVersion.created_at.desc())
    )


def _coerce_prediction_fields(val: float | int | str) -> tuple[float | None, str]:
    label = str(val)
    if label.endswith(".0"):
        label = label[:-2]
    try:
        fval = float(val)
        if math.isfinite(fval):
            return fval, label
    except (TypeError, ValueError):
        pass
    return None, label


def ingest_prediction_events(
    db: Session,
    events: list[PredictionEventIn],
) -> PredictionIngestionResult:
    """Validate, deduplicate, and persist a batch of prediction events."""
    t0 = time.perf_counter()
    accepted = 0
    duplicates_skipped = 0
    validation_warnings = 0
    failed = 0
    accepted_ids: list[str] = []
    errors: list[dict[str, Any]] = []

    model_cache: dict[str, MLModel | None] = {}
    version_cache: dict[tuple[str, str | None], ModelVersion | None] = {}
    seen_in_batch: set[tuple[str, str]] = set()

    for idx, ev in enumerate(events):
        ev_start = time.perf_counter()
        if ev.model_id not in model_cache:
            model_cache[ev.model_id] = resolve_model(db, ev.model_id)
        model = model_cache[ev.model_id]
        if model is None:
            failed += 1
            msg = f"Unknown model '{ev.model_id}'"
            errors.append({"index": idx, "prediction_id": ev.prediction_id, "error": msg})
            db.add(IngestionFailure(model_slug=ev.model_id, reason="unknown_model", details=msg))
            continue

        vkey = (model.id, ev.model_version)
        if vkey not in version_cache:
            version_cache[vkey] = resolve_model_version(db, model, ev.model_version)
        mv = version_cache[vkey]
        if mv is None:
            failed += 1
            msg = f"No model version found for '{model.slug}'"
            errors.append({"index": idx, "prediction_id": ev.prediction_id, "error": msg})
            db.add(IngestionFailure(model_slug=model.slug, reason="unknown_version", details=msg))
            continue

        # Duplicate check per (model_id, prediction_id) — both in-batch and persisted
        batch_key = (model.id, ev.prediction_id)
        dup = (
            batch_key in seen_in_batch
            or db.scalar(
                select(PredictionEvent.id).where(
                    PredictionEvent.model_id == model.id,
                    PredictionEvent.prediction_id == ev.prediction_id,
                )
            )
            is not None
        )
        if dup:
            duplicates_skipped += 1
            db.add(
                IngestionFailure(
                    model_slug=model.slug,
                    reason="duplicate_prediction_id",
                    details=f"Duplicate prediction_id '{ev.prediction_id}' ignored.",
                )
            )
            continue
        seen_in_batch.add(batch_key)

        val_errors = validate_single_event_features(ev.features, mv.feature_schema or {})
        if val_errors:
            validation_warnings += 1

        pred_num, pred_label = _coerce_prediction_fields(ev.prediction)
        ts = ev.timestamp or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        ingestion_ms = round((time.perf_counter() - ev_start) * 1000.0, 3)

        record = PredictionEvent(
            model_id=model.id,
            model_version_id=mv.id,
            prediction_id=ev.prediction_id,
            timestamp=ts,
            features=ev.features,
            prediction=pred_num,
            prediction_label=pred_label,
            confidence=ev.confidence,
            latency_ms=ev.latency_ms,
            ingestion_ms=ingestion_ms,
            is_simulated=ev.is_simulated,
            scenario_tag=ev.scenario_tag,
            has_schema_error=bool(val_errors),
            validation_errors=val_errors,
        )
        db.add(record)
        accepted += 1
        accepted_ids.append(ev.prediction_id)

    db.commit()
    _ = time.perf_counter() - t0
    return PredictionIngestionResult(
        accepted=accepted,
        duplicates_skipped=duplicates_skipped,
        validation_warnings=validation_warnings,
        failed=failed,
        prediction_ids=accepted_ids,
        errors=errors,
    )


def ingest_ground_truth_outcomes(
    db: Session,
    outcomes: list[GroundTruthIn],
) -> GroundTruthIngestionResult:
    """Match delayed ground-truth outcomes to previously ingested prediction events."""
    matched = 0
    unmatched = 0
    duplicates_skipped = 0
    errors: list[dict[str, Any]] = []
    model_cache: dict[str, MLModel | None] = {}
    seen_gt_events: set[str] = set()

    for idx, item in enumerate(outcomes):
        if item.model_id not in model_cache:
            model_cache[item.model_id] = resolve_model(db, item.model_id)
        model = model_cache[item.model_id]
        if model is None:
            unmatched += 1
            errors.append({"index": idx, "prediction_id": item.prediction_id, "error": f"Unknown model '{item.model_id}'"})
            continue

        pred_ev = db.scalar(
            select(PredictionEvent).where(
                PredictionEvent.model_id == model.id,
                PredictionEvent.prediction_id == item.prediction_id,
            )
        )
        if pred_ev is None:
            unmatched += 1
            errors.append(
                {
                    "index": idx,
                    "prediction_id": item.prediction_id,
                    "error": f"No prediction_event found with prediction_id='{item.prediction_id}'",
                }
            )
            continue

        existing_gt = (
            pred_ev.id in seen_gt_events
            or db.scalar(
                select(GroundTruthOutcome.id).where(GroundTruthOutcome.prediction_event_id == pred_ev.id)
            )
            is not None
        )
        if existing_gt:
            duplicates_skipped += 1
            continue
        seen_gt_events.add(pred_ev.id)

        actual_num, actual_label = _coerce_prediction_fields(item.actual_value)
        ts = item.label_timestamp or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        gt = GroundTruthOutcome(
            prediction_event_id=pred_ev.id,
            model_id=model.id,
            prediction_id=item.prediction_id,
            actual_value=actual_num,
            actual_label=actual_label,
            label_timestamp=ts,
            metadata_json=item.metadata,
        )
        db.add(gt)
        matched += 1

    db.commit()
    return GroundTruthIngestionResult(
        matched=matched,
        unmatched=unmatched,
        duplicates_skipped=duplicates_skipped,
        errors=errors,
    )


def save_reference_baseline(
    db: Session,
    model: MLModel,
    model_version: ModelVersion,
    name: str,
    file_bytes: bytes,
    source_format: str,
    notes: str = "",
    type_overrides: dict[str, str] | None = None,
) -> ReferenceDataset:
    """Validate, profile, store a new reference baseline, and archive prior active baseline."""
    df = load_dataframe_from_bytes(file_bytes, source_format)
    if df.empty:
        raise ValueError("Uploaded reference dataset is empty.")

    # Validate required schema columns if feature_schema is defined
    schema = model_version.feature_schema or {}
    required_cols = [c for c, spec in schema.items() if spec.get("required", True)]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Reference dataset is missing required schema columns: {', '.join(missing_cols)}")

    schema_cols = list(schema.keys()) if schema else None
    feature_types = infer_feature_types(df, feature_columns=schema_cols, schema_overrides=schema)
    if type_overrides:
        for k, v in type_overrides.items():
            if k in df.columns and v in ("numerical", "categorical"):
                feature_types[k] = v

    # If model_version has no feature_schema yet, populate it cleanly from baseline
    if not schema:
        new_schema: dict[str, dict[str, Any]] = {}
        for col, ftype in feature_types.items():
            if ftype == "numerical":
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                new_schema[col] = {
                    "dtype": "numerical",
                    "required": True,
                    "min_value": round(float(s.min()), 4) if len(s) else None,
                    "max_value": round(float(s.max()), 4) if len(s) else None,
                }
            else:
                cats = sorted(df[col].dropna().astype(str).unique().tolist())[:50]
                new_schema[col] = {
                    "dtype": "categorical",
                    "required": True,
                    "allowed_values": cats,
                }
        model_version.feature_schema = new_schema

    feature_profiles, prediction_profile = profile_baseline_dataframe(df, feature_types, model.model_type)

    settings = get_settings()
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_fmt = source_format.lower().strip(".")
    out_dir = settings.storage_path / "baselines" / model.slug
    out_dir.mkdir(parents=True, exist_ok=True)
    file_path = out_dir / f"{model_version.version}_{ts_slug}.{safe_fmt}"
    file_path.write_bytes(file_bytes)

    # Explicitly supersede any prior active baseline (preserving history — never silently overwrite!)
    now = datetime.now(timezone.utc)
    prior_actives = db.scalars(
        select(ReferenceDataset).where(
            ReferenceDataset.model_version_id == model_version.id,
            ReferenceDataset.is_active.is_(True),
        )
    ).all()
    for prior in prior_actives:
        prior.is_active = False
        prior.superseded_at = now

    baseline = ReferenceDataset(
        model_id=model.id,
        model_version_id=model_version.id,
        name=name,
        source_format=safe_fmt,
        file_path=str(file_path),
        row_count=int(len(df)),
        feature_types=feature_types,
        feature_profiles=feature_profiles,
        prediction_profile=prediction_profile,
        is_active=True,
        notes=notes,
    )
    db.add(baseline)
    db.commit()
    db.refresh(baseline)
    return baseline
