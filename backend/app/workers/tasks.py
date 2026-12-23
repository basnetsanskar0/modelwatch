"""Background monitoring tasks executable via Celery/Redis or in-process FastAPI background tasks."""

from __future__ import annotations

from datetime import datetime, timezone

from app.core.database import SessionLocal
from app.models.entities import BackgroundJob
from app.services.ingestion_service import resolve_model, resolve_model_version
from app.services.monitoring_service import run_monitoring_evaluation
from app.workers.celery_app import celery_app


def execute_evaluation_job(job_id: str, model_id: str, model_version: str | None = None, window_hours: int | None = None) -> dict:
    db = SessionLocal()
    try:
        job = db.get(BackgroundJob, job_id)
        if job:
            job.status = "running"
            job.started_at = datetime.now(timezone.utc)
            db.commit()

        model = resolve_model(db, model_id)
        if model is None:
            raise ValueError(f"Model '{model_id}' not found.")
        mv = resolve_model_version(db, model, model_version)
        run = run_monitoring_evaluation(
            db,
            model=model,
            model_version=mv,
            window_hours=window_hours,
            trigger_type="background_job",
        )
        result = {"evaluation_run_id": run.id, "overall_health": run.overall_health, "sample_size": run.sample_size}
        if job:
            job.status = "completed"
            job.result_json = result
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
        return result
    except Exception as exc:
        if "job" in locals() and job:
            job.status = "failed"
            job.error_message = str(exc)
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
        raise
    finally:
        db.close()


@celery_app.task(name="modelwatch.run_evaluation")
def run_evaluation_task(job_id: str, model_id: str, model_version: str | None = None, window_hours: int | None = None) -> dict:
    return execute_evaluation_job(job_id, model_id, model_version, window_hours)
