"""Controllable Demo Mode Simulator routes — all events flow through the real ingestion & monitoring pipeline."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import enforce_rate_limit, verify_api_key
from app.schemas.api import SimulatorScenarioRequest
from app.services.demo_service import bootstrap_demo_environment, simulate_scenario_batch

router = APIRouter(
    prefix="/simulator",
    tags=["simulator"],
    dependencies=[Depends(verify_api_key), Depends(enforce_rate_limit)],
)

SCENARIO_CATALOG = [
    {
        "id": "healthy",
        "label": "Healthy Traffic",
        "description": "In-distribution features, nominal serving latency, and expected model accuracy.",
        "category": "nominal",
    },
    {
        "id": "gradual_drift",
        "label": "Gradual Data Drift",
        "description": "Progressive covariate shift across key numerical and categorical inputs.",
        "category": "drift",
    },
    {
        "id": "sudden_drift",
        "label": "Sudden Data Drift",
        "description": "Abrupt regime shift causing critical PSI, KS, and Wasserstein drift alerts.",
        "category": "drift",
    },
    {
        "id": "prediction_drift",
        "label": "Prediction Distribution Shift",
        "description": "Marked change in positive prediction rate and drop in mean confidence.",
        "category": "drift",
    },
    {
        "id": "performance_degradation",
        "label": "Labeled Performance Degradation",
        "description": "Concept drift breaking feature-target relationship, degrading verified F1 / R².",
        "category": "performance",
    },
    {
        "id": "schema_errors",
        "label": "Schema & Data Quality Errors",
        "description": "Injects missing required fields, type mismatches, unseen categories, and extra columns.",
        "category": "quality",
    },
    {
        "id": "latency_spike",
        "label": "Serving Latency Spike",
        "description": "Simulates inference P95/P99 latency regression independent of ingestion latency.",
        "category": "operational",
    },
]


@router.get("/scenarios")
def list_scenarios() -> dict[str, Any]:
    return {
        "demo_models": ["customer-churn", "loan-default-risk", "energy-consumption"],
        "scenarios": SCENARIO_CATALOG,
        "provenance": "All demo datasets are deterministically synthesized for ML observability testing and routed through the real ingestion and monitoring pipeline.",
    }


@router.post("/run")
def run_scenario(payload: SimulatorScenarioRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return simulate_scenario_batch(
            db=db,
            model_slug=payload.model_slug,
            scenario=payload.scenario,
            count=payload.count,
            include_ground_truth=payload.include_ground_truth,
            run_evaluation=payload.run_evaluation,
            seed=payload.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "SIMULATOR_ERROR", "message": str(exc)})


@router.post("/reset")
def reset_demo(db: Session = Depends(get_db)) -> dict[str, Any]:
    return bootstrap_demo_environment(db, force_reset=True)
