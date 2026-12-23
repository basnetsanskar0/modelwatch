"""Lightweight Python client for integrating ML services with ModelWatch."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import httpx


class ModelWatchClient:
    """Synchronous HTTP client for ModelWatch prediction ingestion, ground truth, and evaluations."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/api/v1",
        api_key: str = "mw-dev-key-local",
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"X-API-Key": api_key, "User-Agent": "modelwatch-python-sdk/1.0.0"},
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ModelWatchClient:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def register_model(
        self,
        slug: str,
        name: str,
        model_type: str,
        version: str = "1.0.0",
        description: str = "",
        framework: str = "scikit-learn",
        feature_schema: dict[str, dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "slug": slug,
            "name": name,
            "description": description,
            "model_type": model_type,
            "framework": framework,
            "version": version,
            "feature_schema": feature_schema or {},
            "output_schema": output_schema or {},
        }
        res = self._client.post("/models", json=payload)
        res.raise_for_status()
        return res.json()

    def upload_baseline(
        self,
        model_id: str,
        file_path: str | Path,
        name: str = "Reference Baseline",
        model_version: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        path = Path(file_path)
        data: dict[str, Any] = {"name": name, "notes": notes}
        if model_version:
            data["model_version"] = model_version
        with path.open("rb") as fh:
            res = self._client.post(
                f"/models/{model_id}/baselines",
                files={"file": (path.name, fh)},
                data=data,
            )
        res.raise_for_status()
        return res.json()

    def log_prediction(
        self,
        model_id: str,
        features: dict[str, Any],
        prediction: float | int | str,
        *,
        model_version: str | None = None,
        prediction_id: str | None = None,
        confidence: float | None = None,
        latency_ms: float | None = None,
        timestamp: datetime | None = None,
    ) -> dict[str, Any]:
        payload = {
            "model_id": model_id,
            "model_version": model_version,
            "prediction_id": prediction_id or f"pred-{uuid.uuid4().hex[:12]}",
            "timestamp": (timestamp or datetime.now(timezone.utc)).isoformat(),
            "features": features,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": latency_ms,
        }
        res = self._client.post("/predictions", json=payload)
        res.raise_for_status()
        return res.json()

    def log_predictions_batch(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        res = self._client.post("/predictions/batch", json={"events": events})
        res.raise_for_status()
        return res.json()

    def log_ground_truth(
        self,
        model_id: str,
        prediction_id: str,
        actual_value: float | int | str,
        label_timestamp: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "model_id": model_id,
            "prediction_id": prediction_id,
            "actual_value": actual_value,
            "label_timestamp": (label_timestamp or datetime.now(timezone.utc)).isoformat(),
            "metadata": metadata or {},
        }
        res = self._client.post("/ground-truth", json=payload)
        res.raise_for_status()
        return res.json()

    def log_ground_truth_batch(self, outcomes: list[dict[str, Any]]) -> dict[str, Any]:
        res = self._client.post("/ground-truth/batch", json={"outcomes": outcomes})
        res.raise_for_status()
        return res.json()

    def trigger_evaluation(
        self,
        model_id: str,
        model_version: str | None = None,
        window_hours: int | None = None,
        run_async: bool = False,
    ) -> dict[str, Any]:
        res = self._client.post(
            f"/models/{model_id}/evaluate",
            json={
                "model_version": model_version,
                "window_hours": window_hours,
                "run_async": run_async,
            },
        )
        res.raise_for_status()
        return res.json()

    @contextmanager
    def track_inference(self) -> Iterator[dict[str, float]]:
        """Measure serving latency around model.predict() calls."""
        timing: dict[str, float] = {}
        t0 = time.perf_counter()
        try:
            yield timing
        finally:
            timing["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
