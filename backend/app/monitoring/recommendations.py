"""Transparent, rule-based, evidence-backed retraining & investigation recommendations.

Principles:
- Every recommendation cites exact observed metrics and thresholds.
- Never recommends retraining solely from a single statistical drift alert.
- Prioritizes pipeline/data-quality fixes and ground-truth collection before retraining.
"""

from __future__ import annotations

from typing import Any


def generate_recommendations(
    feature_drift_results: list[dict[str, Any]],
    prediction_drift: dict[str, Any] | None,
    performance: dict[str, Any] | None,
    quality_findings: list[dict[str, Any]],
    operational: dict[str, Any] | None,
    historical_drift_runs_count: int = 0,
    historical_perf_degraded_runs: int = 0,
) -> list[dict[str, Any]]:
    """Synthesize prioritized, evidence-grounded engineering recommendations."""
    recs: list[dict[str, Any]] = []

    critical_quality = [q for q in quality_findings if q.get("severity") == "critical"]
    warning_quality = [q for q in quality_findings if q.get("severity") == "warning"]
    unknown_cat_findings = [q for q in quality_findings if q.get("check_type") == "unknown_category"]
    schema_findings = [
        q for q in quality_findings if q.get("check_type") in ("schema_missing_field", "type_mismatch", "infinite_value")
    ]

    drifted_critical = [f for f in feature_drift_results if f.get("status") == "critical"]
    drifted_warning = [f for f in feature_drift_results if f.get("status") == "warning"]
    drifted_all = drifted_critical + drifted_warning

    perf_status = (performance or {}).get("status", "unavailable")
    gt_coverage = (performance or {}).get("ground_truth_coverage", 0.0)
    eval_count = (performance or {}).get("evaluated_count", 0)

    pred_drift_status = (prediction_drift or {}).get("status", "healthy")
    latency_status = (operational or {}).get("latency_status", "healthy")

    # 1. Pipeline / Schema Integrity First (bad data looks like drift!)
    if schema_findings or critical_quality:
        affected_feats = sorted({q["feature_name"] for q in (schema_findings + critical_quality) if q.get("feature_name")})
        recs.append(
            {
                "id": "review-data-pipeline",
                "priority": "high",
                "category": "data_quality",
                "title": "Review production data pipeline and schema contracts",
                "rationale": (
                    f"Detected {len(critical_quality)} critical data-quality violation(s)"
                    + (f" affecting {', '.join(affected_feats[:5])}" if affected_feats else "")
                    + ". Upstream nulls, type mismatches, or missing fields can cause false drift signals and silent scoring errors."
                ),
                "evidence": [
                    f"{q['check_type']} on {q.get('feature_name') or 'payload'}: {q['affected_rate']*100:.1f}% ({q['affected_count']}/{q['total_count']})"
                    for q in (schema_findings + critical_quality)[:4]
                ],
                "action_items": [
                    "Audit recent feature-store or ETL deployments for schema changes.",
                    "Verify null-imputation and type casting before inference.",
                    "Export DataDoctor findings JSON to inspect malformed records in detail.",
                ],
            }
        )

    # 2. Unknown Categories
    if unknown_cat_findings:
        recs.append(
            {
                "id": "inspect-unknown-categories",
                "priority": "medium",
                "category": "data_quality",
                "title": "Inspect newly introduced categorical values",
                "rationale": (
                    f"{len(unknown_cat_findings)} categorical feature(s) contain unseen levels not present in the reference baseline."
                ),
                "evidence": [
                    f"{q['feature_name']}: unseen values {q.get('sample_details', {}).get('unseen_values', [])[:4]} ({q['affected_rate']*100:.1f}%)"
                    for q in unknown_cat_findings[:3]
                ],
                "action_items": [
                    "Confirm whether new product tiers, regions, or codes were intentionally launched.",
                    "Check one-hot / target encoder unknown-category handling in the serving pipeline.",
                ],
            }
        )

    # 3. Missing Ground Truth when Drift Exists
    if perf_status == "unavailable" and (drifted_all or pred_drift_status in ("warning", "critical")):
        recs.append(
            {
                "id": "collect-ground-truth",
                "priority": "high",
                "category": "evaluation",
                "title": "Collect verified ground-truth labels before deciding on retraining",
                "rationale": (
                    f"Observed input/output shift ({len(drifted_all)} drifted feature(s), prediction drift={pred_drift_status}), "
                    f"but ground-truth performance is currently unavailable (only {eval_count} labeled events; {gt_coverage*100:.1f}% coverage). "
                    "Statistical drift alone does not prove accuracy has degraded."
                ),
                "evidence": [
                    f"Ground-truth coverage: {gt_coverage*100:.1f}% ({eval_count} labeled)",
                    *[
                        f"Feature '{f['feature_name']}': PSI={f.get('psi')}, status={f['status']}"
                        for f in drifted_all[:3]
                    ],
                ],
                "action_items": [
                    "Backfill delayed outcomes via POST /api/v1/ground-truth/batch.",
                    "Sample 100-200 drifted predictions for human or downstream outcome verification.",
                    "Re-run evaluation once sufficient labels arrive.",
                ],
            }
        )

    # 4. Sustained Performance Degradation + Drift -> Consider Retraining (never from a single drift check!)
    if perf_status in ("warning", "critical") and (drifted_critical or historical_perf_degraded_runs >= 1):
        metrics_snapshot = (performance or {}).get("metrics", {})
        metric_summary = ", ".join(
            f"{k}={v}" for k, v in metrics_snapshot.items() if isinstance(v, (int, float))
        )
        sustained = historical_perf_degraded_runs >= 1 or historical_drift_runs_count >= 2
        recs.append(
            {
                "id": "consider-retraining" if sustained else "evaluate-recent-labeled",
                "priority": "high" if perf_status == "critical" else "medium",
                "category": "retraining" if sustained else "evaluation",
                "title": (
                    "Consider scheduled retraining on recent labeled production data"
                    if sustained
                    else "Evaluate model across cohorts on recent labeled data"
                ),
                "rationale": (
                    f"Confirmed ground-truth performance degradation (status={perf_status}, {eval_count} labeled predictions) "
                    f"coincides with {len(drifted_all)} drifted input feature(s)."
                    + (
                        " Degradation is corroborated across multiple evaluation windows, supporting a controlled retraining workflow."
                        if sustained
                        else " Verify whether degradation persists across a second window and is not caused by an upstream data bug before retraining."
                    )
                ),
                "evidence": [
                    f"Performance metrics: {metric_summary}",
                    f"Evaluated labeled predictions: {eval_count} ({gt_coverage*100:.1f}% coverage)",
                    *[f"Drifted feature '{f['feature_name']}': PSI={f.get('psi')}" for f in drifted_all[:3]],
                ],
                "action_items": [
                    "Slice errors by the top drifted features to isolate affected sub-populations.",
                    "Train a challenger model on fresh labeled data and register it in MLflow.",
                    "Compare challenger vs current version side-by-side in Model Comparison before promoting.",
                ],
            }
        )
    elif perf_status in ("warning", "critical"):
        # Performance dropped WITHOUT major input drift -> concept drift!
        recs.append(
            {
                "id": "investigate-concept-drift",
                "priority": "high",
                "category": "performance",
                "title": "Investigate potential concept drift (target relationship shift)",
                "rationale": (
                    f"Ground-truth performance degraded (status={perf_status}) while input feature distributions remained largely stable. "
                    "This pattern is characteristic of concept drift or label-definition changes."
                ),
                "evidence": [
                    f"Performance status: {perf_status} on {eval_count} labeled events",
                    f"Critical drifted features: {len(drifted_critical)}",
                ],
                "action_items": [
                    "Audit whether business rules or target label definitions changed upstream.",
                    "Inspect confusion matrix / residual plots for systematic bias shifts.",
                    "Collect fresh labeled cohorts and validate feature predictive power.",
                ],
            }
        )
    elif drifted_all and perf_status == "healthy":
        # Drift occurred, but performance is STILL healthy!
        recs.append(
            {
                "id": "monitor-drift-no-retrain-yet",
                "priority": "low",
                "category": "drift",
                "title": "Investigate incoming feature shifts — retraining not yet warranted",
                "rationale": (
                    f"{len(drifted_all)} feature(s) shifted relative to baseline, but verified ground-truth performance "
                    f"remains healthy across {eval_count} labeled predictions. Avoid unnecessary retraining churn."
                ),
                "evidence": [
                    f"Performance status: healthy ({eval_count} labeled events)",
                    *[f"Feature '{f['feature_name']}': PSI={f.get('psi')} ({f['status']})" for f in drifted_all[:3]],
                ],
                "action_items": [
                    "Track whether drifted features are high-importance drivers in Explainability.",
                    "Keep monitoring upcoming evaluation windows for emerging performance impact.",
                ],
            }
        )

    # 5. Operational Latency
    if latency_status in ("warning", "critical"):
        serving = (operational or {}).get("serving_latency", {})
        recs.append(
            {
                "id": "investigate-serving-latency",
                "priority": "high" if latency_status == "critical" else "medium",
                "category": "operational",
                "title": "Investigate model-serving latency regression",
                "rationale": (
                    f"Serving P95 latency reached {serving.get('p95_ms')} ms (P99={serving.get('p99_ms')} ms), "
                    "exceeding configured operational SLO thresholds."
                ),
                "evidence": [
                    f"Serving P50={serving.get('p50_ms')} ms, P95={serving.get('p95_ms')} ms, P99={serving.get('p99_ms')} ms",
                    f"Ingestion processing P95={(operational or {}).get('ingestion_latency', {}).get('p95_ms')} ms",
                ],
                "action_items": [
                    "Profile inference container CPU/memory saturation and batching concurrency.",
                    "Check external feature-store lookup latency preceding model scoring.",
                ],
            }
        )

    # 6. Healthy baseline recommendation when nothing is wrong
    if not recs:
        if warning_quality:
            recs.append(
                {
                    "id": "minor-quality-warnings",
                    "priority": "low",
                    "category": "data_quality",
                    "title": "Review minor data-quality warnings",
                    "rationale": f"Model health is generally stable, with {len(warning_quality)} low-severity quality warning(s).",
                    "evidence": [
                        f"{q['check_type']} on {q.get('feature_name') or 'payload'}: {q['affected_rate']*100:.1f}%"
                        for q in warning_quality[:3]
                    ],
                    "action_items": ["Inspect Feature Analysis tab to confirm warnings are expected."],
                }
            )
        else:
            recs.append(
                {
                    "id": "system-healthy",
                    "priority": "info",
                    "category": "healthy",
                    "title": "Model operating within expected bounds",
                    "rationale": (
                        "No practically significant drift, critical quality issues, or performance threshold breaches "
                        "were observed in the current evaluation window."
                    ),
                    "evidence": [
                        f"Evaluated features: {len(feature_drift_results)}",
                        f"Ground-truth status: {perf_status} ({eval_count} labeled)",
                    ],
                    "action_items": [
                        "Continue automated periodic evaluations and ground-truth ingestion.",
                    ],
                }
            )

    return recs
