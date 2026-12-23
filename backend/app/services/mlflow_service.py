"""Local MLflow tracking integration for model versions, parameters, and baseline metrics."""

from __future__ import annotations

import logging
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger("modelwatch.mlflow")


def log_model_version_to_mlflow(
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
) -> str | None:
    """Log model version metadata and training metrics to local MLflow store."""
    try:
        import mlflow

        settings = get_settings()
        mlruns_dir = (settings.storage_path / "mlruns").resolve()
        mlruns_dir.mkdir(parents=True, exist_ok=True)
        tracking_uri = settings.mlflow_tracking_uri
        if tracking_uri.startswith("file:./"):
            tracking_uri = mlruns_dir.as_uri()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=run_name) as run:
            for k, v in params.items():
                mlflow.log_param(str(k), str(v))
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(str(k), float(v))
            if tags:
                mlflow.set_tags(tags)
            return run.info.run_id
    except Exception as exc:
        logger.warning("MLflow logging skipped: %s", exc)
        return None
