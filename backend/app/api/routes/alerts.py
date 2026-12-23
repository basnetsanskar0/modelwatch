"""Incident management and configurable alert rules routes."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import enforce_rate_limit, verify_api_key
from app.models.entities import AlertRule, Incident, MLModel, ModelVersion
from app.schemas.api import AlertRuleCreate, AlertRuleOut, IncidentActionRequest, IncidentOut
from app.services.ingestion_service import resolve_model

router = APIRouter(
    tags=["alerts"],
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)


@router.get("/incidents", response_model=list[IncidentOut])
def list_incidents(
    model_id: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    severity: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    stmt = select(Incident)
    if model_id:
        m = resolve_model(db, model_id)
        if not m:
            return []
        stmt = stmt.where(Incident.model_id == m.id)
    if status_filter:
        stmt = stmt.where(Incident.status == status_filter)
    if severity:
        stmt = stmt.where(Incident.severity == severity)

    rows = db.scalars(stmt.order_by(Incident.created_at.desc()).limit(limit)).all()
    model_map = {m.id: m for m in db.scalars(select(MLModel)).all()}
    version_map = {v.id: v.version for v in db.scalars(select(ModelVersion)).all()}

    results = []
    for inc in rows:
        m = model_map.get(inc.model_id)
        out = IncidentOut.model_validate(inc)
        out.model_slug = m.slug if m else None
        out.model_name = m.name if m else None
        out.model_version = version_map.get(inc.model_version_id) if inc.model_version_id else None
        results.append(out)
    return results


@router.post("/incidents/{incident_id}/action", response_model=IncidentOut)
def update_incident_status(incident_id: str, payload: IncidentActionRequest, db: Session = Depends(get_db)):
    inc = db.get(Incident, incident_id)
    if not inc:
        raise HTTPException(status_code=404, detail={"code": "INCIDENT_NOT_FOUND", "message": "Incident not found."})

    now = datetime.now(timezone.utc)
    if payload.action == "acknowledge":
        inc.status = "acknowledged"
        inc.acknowledged_at = now
    elif payload.action == "resolve":
        inc.status = "resolved"
        inc.resolved_at = now
        if payload.note:
            inc.resolution_note = payload.note
    elif payload.action == "reopen":
        inc.status = "open"
        inc.resolved_at = None

    inc.updated_at = now
    db.commit()
    db.refresh(inc)

    m = db.get(MLModel, inc.model_id)
    mv = db.get(ModelVersion, inc.model_version_id) if inc.model_version_id else None
    out = IncidentOut.model_validate(inc)
    out.model_slug = m.slug if m else None
    out.model_name = m.name if m else None
    out.model_version = mv.version if mv else None
    return out


@router.get("/models/{model_id}/alert-rules", response_model=list[AlertRuleOut])
def list_alert_rules(model_id: str, db: Session = Depends(get_db)):
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    rules = db.scalars(
        select(AlertRule).where(AlertRule.model_id == model.id).order_by(AlertRule.created_at.asc())
    ).all()
    return [AlertRuleOut.model_validate(r) for r in rules]


@router.post("/models/{model_id}/alert-rules", response_model=AlertRuleOut, status_code=status.HTTP_201_CREATED)
def create_alert_rule(model_id: str, payload: AlertRuleCreate, db: Session = Depends(get_db)):
    model = resolve_model(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail={"code": "MODEL_NOT_FOUND", "message": "Model not found."})
    rule = AlertRule(model_id=model.id, **payload.model_dump())
    db.add(rule)
    db.commit()
    db.refresh(rule)
    return AlertRuleOut.model_validate(rule)


@router.patch("/alert-rules/{rule_id}", response_model=AlertRuleOut)
def toggle_or_update_rule(
    rule_id: str,
    enabled: bool | None = Query(default=None),
    threshold: float | None = Query(default=None),
    db: Session = Depends(get_db),
):
    rule = db.get(AlertRule, rule_id)
    if not rule:
        raise HTTPException(status_code=404, detail={"code": "RULE_NOT_FOUND", "message": "Alert rule not found."})
    if enabled is not None:
        rule.enabled = enabled
    if threshold is not None:
        rule.threshold = threshold
    db.commit()
    db.refresh(rule)
    return AlertRuleOut.model_validate(rule)


@router.delete("/alert-rules/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_alert_rule(rule_id: str, db: Session = Depends(get_db)):
    rule = db.get(AlertRule, rule_id)
    if not rule:
        raise HTTPException(status_code=404, detail={"code": "RULE_NOT_FOUND", "message": "Alert rule not found."})
    db.delete(rule)
    db.commit()
