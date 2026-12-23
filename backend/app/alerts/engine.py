"""Alert evaluation engine with fingerprint deduplication, cooldowns, and optional webhooks."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import AlertRule, EvaluationRun, Incident, MLModel

logger = logging.getLogger("modelwatch.alerts")


def _compare(observed: float, operator: str, threshold: float) -> bool:
    if operator == "gte":
        return observed >= threshold
    if operator == "gt":
        return observed > threshold
    if operator == "lte":
        return observed <= threshold
    if operator == "lt":
        return observed < threshold
    return False


def _extract_rule_candidates(
    rule: AlertRule,
    feature_drifts: list[dict[str, Any]],
    prediction_drift: dict[str, Any] | None,
    performance: dict[str, Any] | None,
    quality_findings: list[dict[str, Any]],
    operational: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return list of triggered candidate alert payloads for a given rule."""
    triggered: list[dict[str, Any]] = []

    if rule.rule_type == "feature_drift":
        for fd in feature_drifts:
            if fd.get("status") == "insufficient_data":
                continue
            metric_val = fd.get(rule.metric_name)
            if metric_val is None:
                continue
            if _compare(float(metric_val), rule.operator, rule.threshold):
                triggered.append(
                    {
                        "fingerprint": f"{rule.model_id}:feature_drift:{fd['feature_name']}:{rule.metric_name}:{rule.severity}",
                        "title": f"Feature drift on '{fd['feature_name']}' ({rule.metric_name.upper()}={metric_val:.3f})",
                        "condition_summary": (
                            f"Feature '{fd['feature_name']}' {rule.metric_name} observed at {metric_val:.4f} "
                            f"({rule.operator} threshold {rule.threshold})."
                        ),
                        "observed_value": float(metric_val),
                        "threshold_value": rule.threshold,
                        "evidence": {
                            "feature_name": fd["feature_name"],
                            "feature_type": fd["feature_type"],
                            "psi": fd.get("psi"),
                            "js_divergence": fd.get("js_divergence"),
                            "p_value": fd.get("p_value"),
                            "adjusted_p_value": fd.get("adjusted_p_value"),
                            "sample_size": fd.get("sample_size"),
                            "explanation": fd.get("explanation"),
                        },
                        "investigation_steps": [
                            f"Inspect baseline vs current distribution for '{fd['feature_name']}' in Drift Explorer.",
                            "Verify whether upstream ETL, feature scaling, or user segments changed recently.",
                            "Check whether verified ground-truth performance has been affected before retraining.",
                        ],
                    }
                )

    elif rule.rule_type == "prediction_drift" and prediction_drift:
        if prediction_drift.get("status") != "insufficient_data":
            metric_val = prediction_drift.get(rule.metric_name)
            if metric_val is not None and _compare(float(metric_val), rule.operator, rule.threshold):
                triggered.append(
                    {
                        "fingerprint": f"{rule.model_id}:prediction_drift:{rule.metric_name}:{rule.severity}",
                        "title": f"Prediction distribution shift ({rule.metric_name}={metric_val:.3f})",
                        "condition_summary": (
                            f"Model output {rule.metric_name} observed at {metric_val:.4f} "
                            f"({rule.operator} threshold {rule.threshold})."
                        ),
                        "observed_value": float(metric_val),
                        "threshold_value": rule.threshold,
                        "evidence": {
                            "psi": prediction_drift.get("psi"),
                            "js_divergence": prediction_drift.get("js_divergence"),
                            "positive_rate_baseline": prediction_drift.get("positive_rate_baseline"),
                            "positive_rate_current": prediction_drift.get("positive_rate_current"),
                            "mean_confidence_current": prediction_drift.get("mean_confidence_current"),
                            "note": "Prediction drift does not confirm accuracy drop without ground-truth labels.",
                        },
                        "investigation_steps": [
                            "Compare prediction class/value histograms against reference baseline.",
                            "Correlate output shift with top drifted input features.",
                            "Ingest recent ground-truth outcomes to verify real accuracy impact.",
                        ],
                    }
                )

    elif rule.rule_type == "performance" and performance:
        if performance.get("status") != "unavailable":
            metrics_map = performance.get("metrics", {})
            metric_val = metrics_map.get(rule.metric_name)
            if metric_val is not None and _compare(float(metric_val), rule.operator, rule.threshold):
                triggered.append(
                    {
                        "fingerprint": f"{rule.model_id}:performance:{rule.metric_name}:{rule.severity}",
                        "title": f"Performance degradation: {rule.metric_name.upper()}={metric_val:.3f}",
                        "condition_summary": (
                            f"Verified {rule.metric_name} dropped to {metric_val:.4f} "
                            f"({rule.operator} threshold {rule.threshold}) across {performance.get('evaluated_count')} labeled events."
                        ),
                        "observed_value": float(metric_val),
                        "threshold_value": rule.threshold,
                        "evidence": {
                            "evaluated_count": performance.get("evaluated_count"),
                            "ground_truth_coverage": performance.get("ground_truth_coverage"),
                            "metrics": {k: v for k, v in metrics_map.items() if isinstance(v, (int, float))},
                        },
                        "investigation_steps": [
                            "Review confusion matrix / residual plots in the Performance tab.",
                            "Check Feature Analysis for upstream data quality regressions.",
                            "Evaluate challenger retraining candidates in Model Comparison.",
                        ],
                    }
                )

    elif rule.rule_type == "latency" and operational:
        serving = operational.get("serving_latency", {})
        metric_val = serving.get(rule.metric_name)
        if metric_val is not None and _compare(float(metric_val), rule.operator, rule.threshold):
            triggered.append(
                {
                    "fingerprint": f"{rule.model_id}:latency:{rule.metric_name}:{rule.severity}",
                    "title": f"High serving latency ({rule.metric_name}={metric_val:.1f} ms)",
                    "condition_summary": (
                        f"Model-serving {rule.metric_name} reached {metric_val:.1f} ms "
                        f"({rule.operator} threshold {rule.threshold} ms)."
                    ),
                    "observed_value": float(metric_val),
                    "threshold_value": rule.threshold,
                    "evidence": {
                        "serving_latency": serving,
                        "ingestion_latency": operational.get("ingestion_latency"),
                    },
                    "investigation_steps": [
                        "Confirm spike is in model serving (latency_ms) rather than ModelWatch ingestion.",
                        "Inspect inference service CPU/GPU utilization and feature-store lookup times.",
                    ],
                }
            )

    elif rule.rule_type == "data_quality":
        for q in quality_findings:
            rate = float(q.get("affected_rate", 0.0))
            if rule.metric_name in ("any_violation_rate", q.get("check_type")) and _compare(rate, rule.operator, rule.threshold):
                feat_label = q.get("feature_name") or "payload"
                triggered.append(
                    {
                        "fingerprint": f"{rule.model_id}:quality:{q['check_type']}:{feat_label}",
                        "title": f"Data quality issue: {q['check_type']} on '{feat_label}' ({rate*100:.1f}%)",
                        "condition_summary": (
                            f"{q['check_type']} affected {q['affected_count']}/{q['total_count']} "
                            f"({rate*100:.1f}%) events ({rule.operator} {rule.threshold*100:.1f}%)."
                        ),
                        "observed_value": rate,
                        "threshold_value": rule.threshold,
                        "evidence": q,
                        "investigation_steps": [
                            q.get("recommendation", "Inspect incoming payloads in Prediction Explorer."),
                            "Validate upstream schema contracts and feature pipeline transformations.",
                        ],
                    }
                )

    elif rule.rule_type == "volume" and operational:
        vol = float(operational.get("total_predictions", 0))
        if _compare(vol, rule.operator, rule.threshold):
            triggered.append(
                {
                    "fingerprint": f"{rule.model_id}:volume:{rule.metric_name}",
                    "title": f"Unexpected prediction volume ({int(vol)} events)",
                    "condition_summary": f"Prediction volume observed at {int(vol)} ({rule.operator} {rule.threshold}).",
                    "observed_value": vol,
                    "threshold_value": rule.threshold,
                    "evidence": {"total_predictions": int(vol), "throughput_per_hour": operational.get("throughput_per_hour")},
                    "investigation_steps": [
                        "Verify upstream traffic routing and ingestion client connectivity.",
                    ],
                }
            )

    return triggered


def _dispatch_webhook(url: str, payload: dict[str, Any]) -> None:
    try:
        with httpx.Client(timeout=4.0) as client:
            client.post(url, json=payload)
    except Exception as exc:
        logger.warning("Webhook delivery failed for %s: %s", url, exc)


def evaluate_alert_rules(
    db: Session,
    model: MLModel,
    eval_run: EvaluationRun,
    feature_drifts: list[dict[str, Any]],
    prediction_drift: dict[str, Any] | None,
    performance: dict[str, Any] | None,
    quality_findings: list[dict[str, Any]],
    operational: dict[str, Any] | None,
) -> list[Incident]:
    """Evaluate active alert rules with deduplication and cooldown enforcement."""
    rules = db.scalars(
        select(AlertRule).where(AlertRule.model_id == model.id, AlertRule.enabled.is_(True))
    ).all()

    now = datetime.now(timezone.utc)
    created_or_updated: list[Incident] = []

    for rule in rules:
        candidates = _extract_rule_candidates(
            rule, feature_drifts, prediction_drift, performance, quality_findings, operational
        )
        for cand in candidates:
            fp = cand["fingerprint"]
            # Check for existing open/acknowledged incident with same fingerprint (deduplication)
            existing_active = db.scalar(
                select(Incident)
                .where(
                    Incident.model_id == model.id,
                    Incident.fingerprint == fp,
                    Incident.status.in_(["open", "acknowledged"]),
                )
                .order_by(Incident.created_at.desc())
            )
            if existing_active is not None:
                existing_active.occurrence_count += 1
                existing_active.observed_value = cand["observed_value"]
                existing_active.evidence_json = cand["evidence"]
                existing_active.evaluation_run_id = eval_run.id
                existing_active.window_start = eval_run.window_start
                existing_active.window_end = eval_run.window_end
                existing_active.updated_at = now
                created_or_updated.append(existing_active)
                continue

            # Check cooldown against recently created/resolved incident with same fingerprint
            if rule.cooldown_minutes > 0:
                cooldown_cutoff = now - timedelta(minutes=rule.cooldown_minutes)
                recent_inc = db.scalar(
                    select(Incident)
                    .where(
                        Incident.model_id == model.id,
                        Incident.fingerprint == fp,
                        Incident.created_at >= cooldown_cutoff,
                    )
                    .order_by(Incident.created_at.desc())
                )
                if recent_inc is not None:
                    continue

            inc = Incident(
                model_id=model.id,
                model_version_id=eval_run.model_version_id,
                alert_rule_id=rule.id,
                evaluation_run_id=eval_run.id,
                fingerprint=fp,
                title=cand["title"],
                severity=rule.severity,
                status="open",
                condition_summary=cand["condition_summary"],
                observed_value=cand["observed_value"],
                threshold_value=cand["threshold_value"],
                window_start=eval_run.window_start,
                window_end=eval_run.window_end,
                evidence_json=cand["evidence"],
                investigation_steps=cand["investigation_steps"],
                occurrence_count=1,
            )
            db.add(inc)
            db.flush()
            created_or_updated.append(inc)

            webhook_url = rule.webhook_url or (model.monitoring_config.webhook_url if model.monitoring_config else None)
            if webhook_url:
                _dispatch_webhook(
                    webhook_url,
                    {
                        "event": "modelwatch.incident.created",
                        "model_slug": model.slug,
                        "severity": inc.severity,
                        "title": inc.title,
                        "condition": inc.condition_summary,
                        "observed_value": inc.observed_value,
                        "threshold_value": inc.threshold_value,
                        "created_at": inc.created_at.isoformat(),
                    },
                )

    return created_or_updated


def create_default_alert_rules(db: Session, model: MLModel) -> None:
    """Create sensible, transparent default alert rules for a newly registered model."""
    is_reg = model.model_type == "regression"
    perf_metric = "r2" if is_reg else "f1"
    perf_warn = 0.72 if is_reg else 0.78
    perf_crit = 0.55 if is_reg else 0.70

    defaults = [
        AlertRule(
            model_id=model.id,
            name="Critical Feature Drift (PSI >= 0.25)",
            rule_type="feature_drift",
            metric_name="psi",
            operator="gte",
            threshold=0.25,
            severity="critical",
            cooldown_minutes=30,
        ),
        AlertRule(
            model_id=model.id,
            name="Warning Feature Drift (PSI >= 0.12)",
            rule_type="feature_drift",
            metric_name="psi",
            operator="gte",
            threshold=0.12,
            severity="warning",
            cooldown_minutes=30,
        ),
        AlertRule(
            model_id=model.id,
            name="Prediction Distribution Shift (PSI >= 0.20)",
            rule_type="prediction_drift",
            metric_name="psi",
            operator="gte",
            threshold=0.20,
            severity="warning",
            cooldown_minutes=30,
        ),
        AlertRule(
            model_id=model.id,
            name=f"Performance Warning ({perf_metric.upper()} <= {perf_warn})",
            rule_type="performance",
            metric_name=perf_metric,
            operator="lte",
            threshold=perf_warn,
            severity="warning",
            cooldown_minutes=30,
        ),
        AlertRule(
            model_id=model.id,
            name=f"Performance Critical ({perf_metric.upper()} <= {perf_crit})",
            rule_type="performance",
            metric_name=perf_metric,
            operator="lte",
            threshold=perf_crit,
            severity="critical",
            cooldown_minutes=30,
        ),
        AlertRule(
            model_id=model.id,
            name="Serving Latency P95 Critical (>= 250ms)",
            rule_type="latency",
            metric_name="p95_ms",
            operator="gte",
            threshold=250.0,
            severity="critical",
            cooldown_minutes=15,
        ),
        AlertRule(
            model_id=model.id,
            name="Data Quality Violation Rate (>= 10%)",
            rule_type="data_quality",
            metric_name="any_violation_rate",
            operator="gte",
            threshold=0.10,
            severity="warning",
            cooldown_minutes=30,
        ),
    ]
    for r in defaults:
        db.add(r)
