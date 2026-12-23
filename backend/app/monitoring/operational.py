"""Operational telemetry calculations separating serving latency from ingestion overhead."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import numpy as np


def evaluate_operational_metrics(
    events: list[dict[str, Any]],
    window_start: datetime,
    window_end: datetime,
    failed_ingestion_count: int = 0,
    p95_warning_ms: float = 120.0,
    p95_critical_ms: float = 250.0,
) -> dict[str, Any]:
    """Compute throughput, serving latency percentiles, ingestion processing latency, and volume buckets."""
    total_events = len(events)
    duration_seconds = max((window_end - window_start).total_seconds(), 60.0)
    duration_hours = duration_seconds / 3600.0

    serving_latencies = np.array(
        [float(e["latency_ms"]) for e in events if e.get("latency_ms") is not None and np.isfinite(e["latency_ms"])],
        dtype=float,
    )
    ingestion_latencies = np.array(
        [float(e["ingestion_ms"]) for e in events if e.get("ingestion_ms") is not None and np.isfinite(e["ingestion_ms"])],
        dtype=float,
    )

    serving_stats: dict[str, float | None] = {
        "avg_ms": round(float(np.mean(serving_latencies)), 2) if serving_latencies.size else None,
        "p50_ms": round(float(np.percentile(serving_latencies, 50)), 2) if serving_latencies.size else None,
        "p95_ms": round(float(np.percentile(serving_latencies, 95)), 2) if serving_latencies.size else None,
        "p99_ms": round(float(np.percentile(serving_latencies, 99)), 2) if serving_latencies.size else None,
        "max_ms": round(float(np.max(serving_latencies)), 2) if serving_latencies.size else None,
        "sample_count": int(serving_latencies.size),
    }

    ingestion_stats: dict[str, float | None] = {
        "avg_ms": round(float(np.mean(ingestion_latencies)), 2) if ingestion_latencies.size else None,
        "p50_ms": round(float(np.percentile(ingestion_latencies, 50)), 2) if ingestion_latencies.size else None,
        "p95_ms": round(float(np.percentile(ingestion_latencies, 95)), 2) if ingestion_latencies.size else None,
        "sample_count": int(ingestion_latencies.size),
    }

    # Build hourly (or fine-grained) volume & latency series
    buckets: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "latencies": [], "errors": 0})
    last_received: datetime | None = None
    for e in events:
        ts: datetime = e["timestamp"]
        if last_received is None or ts > last_received:
            last_received = ts
        bucket_key = ts.strftime("%Y-%m-%d %H:00")
        buckets[bucket_key]["count"] += 1
        if e.get("latency_ms") is not None:
            buckets[bucket_key]["latencies"].append(float(e["latency_ms"]))
        if e.get("has_schema_error"):
            buckets[bucket_key]["errors"] += 1

    timeline = []
    for key in sorted(buckets.keys()):
        b = buckets[key]
        lats = np.array(b["latencies"], dtype=float)
        timeline.append(
            {
                "bucket": key,
                "volume": b["count"],
                "avg_latency_ms": round(float(np.mean(lats)), 2) if lats.size else None,
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats.size else None,
                "schema_errors": b["errors"],
            }
        )

    p95 = serving_stats["p95_ms"]
    if p95 is None:
        latency_status = "unknown"
    elif p95 >= p95_critical_ms:
        latency_status = "critical"
    elif p95 >= p95_warning_ms:
        latency_status = "warning"
    else:
        latency_status = "healthy"

    return {
        "total_predictions": total_events,
        "throughput_per_hour": round(total_events / max(duration_hours, 1e-3), 2),
        "throughput_per_minute": round(total_events / max(duration_seconds / 60.0, 1.0), 3),
        "failed_ingestion_events": failed_ingestion_count,
        "last_received_at": last_received.isoformat() if last_received else None,
        "serving_latency": serving_stats,
        "ingestion_latency": ingestion_stats,
        "latency_status": latency_status,
        "latency_note": (
            "Model-serving latency is reported by the inference service (latency_ms) and tracked "
            "separately from ModelWatch ingestion processing overhead (ingestion_ms)."
        ),
        "timeline": timeline[-48:],
    }
