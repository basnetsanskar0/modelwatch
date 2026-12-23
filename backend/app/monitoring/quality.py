"""Automated production input data quality validation engine.

Structured with DataDoctor-compatible finding codes and export schema so findings can
seamlessly feed into the companion DataDoctor data-quality workbench.
"""

from __future__ import annotations

import math
from typing import Any


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return False


def _is_infinite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isinf(float(val))


def validate_single_event_features(
    features: dict[str, Any],
    feature_schema: dict[str, dict[str, Any]],
) -> list[str]:
    """Lightweight ingestion-time validation returning human-readable schema warnings."""
    errors: list[str] = []
    if not feature_schema:
        return errors

    for feat, spec in feature_schema.items():
        required = spec.get("required", True)
        if feat not in features or _is_missing(features.get(feat)):
            if required:
                errors.append(f"missing_required:{feat}")
            continue

        val = features[feat]
        if _is_infinite(val):
            errors.append(f"infinite_value:{feat}")
            continue

        dtype = spec.get("dtype", "numerical")
        if dtype == "numerical":
            try:
                num = float(val)
                if math.isnan(num) or math.isinf(num):
                    errors.append(f"non_finite:{feat}")
                else:
                    min_v = spec.get("min_value")
                    max_v = spec.get("max_value")
                    if min_v is not None and num < float(min_v):
                        errors.append(f"below_min:{feat}")
                    if max_v is not None and num > float(max_v):
                        errors.append(f"above_max:{feat}")
            except (TypeError, ValueError):
                errors.append(f"type_mismatch:{feat}")
        elif dtype == "categorical":
            allowed = spec.get("allowed_values")
            if allowed and str(val) not in {str(a) for a in allowed}:
                errors.append(f"unknown_category:{feat}")

    extra_keys = set(features.keys()) - set(feature_schema.keys())
    for extra in sorted(extra_keys):
        errors.append(f"unexpected_field:{extra}")

    return errors


def evaluate_data_quality(
    events_features: list[dict[str, Any]],
    feature_schema: dict[str, dict[str, Any]],
    baseline_profiles: dict[str, Any],
    missing_warning: float = 0.05,
    missing_critical: float = 0.15,
    duplicate_attempts: int = 0,
    malformed_attempts: int = 0,
) -> list[dict[str, Any]]:
    """Run batch data quality diagnostics over production feature payloads."""
    total = len(events_features)
    findings: list[dict[str, Any]] = []

    if duplicate_attempts > 0:
        findings.append(
            {
                "check_type": "duplicate_events",
                "feature_name": None,
                "severity": "warning" if duplicate_attempts < 20 else "critical",
                "affected_count": duplicate_attempts,
                "total_count": total + duplicate_attempts,
                "affected_rate": round(duplicate_attempts / max(total + duplicate_attempts, 1), 5),
                "sample_details": {"duplicate_prediction_ids": duplicate_attempts},
                "recommendation": "Check upstream retry logic or idempotency keys in the prediction producer.",
                "datadoctor_code": "DD_DUPLICATE_KEY",
            }
        )

    if malformed_attempts > 0:
        findings.append(
            {
                "check_type": "malformed_record",
                "feature_name": None,
                "severity": "critical" if malformed_attempts >= 5 else "warning",
                "affected_count": malformed_attempts,
                "total_count": total + malformed_attempts,
                "affected_rate": round(malformed_attempts / max(total + malformed_attempts, 1), 5),
                "sample_details": {"rejected_payloads": malformed_attempts},
                "recommendation": "Inspect API ingestion failure logs and client serialization contracts.",
                "datadoctor_code": "DD_MALFORMED_RECORD",
            }
        )

    if total == 0:
        return findings

    monitored_features = set(feature_schema.keys()) | set(baseline_profiles.keys())

    # Detect unexpected extra schema columns
    extra_counts: dict[str, int] = {}
    for row in events_features:
        for k in row.keys():
            if monitored_features and k not in monitored_features:
                extra_counts[k] = extra_counts.get(k, 0) + 1
    for extra_col, cnt in extra_counts.items():
        findings.append(
            {
                "check_type": "schema_extra_field",
                "feature_name": extra_col,
                "severity": "info" if cnt / total < 0.25 else "warning",
                "affected_count": cnt,
                "total_count": total,
                "affected_rate": round(cnt / total, 5),
                "sample_details": {"unexpected_column": extra_col},
                "recommendation": f"Verify whether '{extra_col}' was added intentionally by an upstream schema release.",
                "datadoctor_code": "DD_SCHEMA_EXTRA_COL",
            }
        )

    for feat in sorted(monitored_features):
        spec = feature_schema.get(feat, {})
        base_prof = baseline_profiles.get(feat, {})
        dtype = spec.get("dtype") or base_prof.get("type", "numerical")

        missing_cnt = 0
        absent_cnt = 0
        type_err_cnt = 0
        inf_cnt = 0
        range_err_cnt = 0
        unknown_cat_cnt = 0
        unknown_samples: set[str] = set()
        range_samples: list[float] = []

        min_v = spec.get("min_value")
        max_v = spec.get("max_value")
        # Fall back to generous baseline bounds if schema range is unset
        if min_v is None and base_prof.get("min") is not None and base_prof.get("std") is not None:
            spread = max(float(base_prof["std"]) * 4.0, abs(float(base_prof["max"]) - float(base_prof["min"])) * 0.25)
            min_v = float(base_prof["min"]) - spread
            max_v = float(base_prof["max"]) + spread

        allowed_cats = (
            {str(x) for x in spec["allowed_values"]}
            if spec.get("allowed_values")
            else ({str(x) for x in base_prof.get("categories", []) if x != "__OTHER__"} or None)
        )

        for row in events_features:
            if feat not in row:
                absent_cnt += 1
                missing_cnt += 1
                continue
            val = row[feat]
            if _is_missing(val):
                missing_cnt += 1
                continue
            if _is_infinite(val):
                inf_cnt += 1
                continue

            if dtype == "numerical":
                if isinstance(val, bool):
                    type_err_cnt += 1
                    continue
                try:
                    num = float(val)
                    if math.isnan(num):
                        missing_cnt += 1
                        continue
                    if math.isinf(num):
                        inf_cnt += 1
                        continue
                    if (min_v is not None and num < float(min_v)) or (max_v is not None and num > float(max_v)):
                        range_err_cnt += 1
                        if len(range_samples) < 5:
                            range_samples.append(round(num, 4))
                except (TypeError, ValueError):
                    type_err_cnt += 1
            else:
                sval = str(val)
                if allowed_cats is not None and sval not in allowed_cats:
                    unknown_cat_cnt += 1
                    if len(unknown_samples) < 10:
                        unknown_samples.add(sval)

        # Record schema missing field if absent in > 25% of payloads
        if absent_cnt > 0 and (absent_cnt / total) >= missing_warning:
            rate = absent_cnt / total
            findings.append(
                {
                    "check_type": "schema_missing_field",
                    "feature_name": feat,
                    "severity": "critical" if rate >= missing_critical else "warning",
                    "affected_count": absent_cnt,
                    "total_count": total,
                    "affected_rate": round(rate, 5),
                    "sample_details": {"absent_from_payload_count": absent_cnt},
                    "recommendation": f"Field '{feat}' is missing from {rate:.1%} of payloads. Inspect upstream feature extractor.",
                    "datadoctor_code": "DD_SCHEMA_MISSING_COL",
                }
            )
        elif missing_cnt > 0 and (missing_cnt / total) >= missing_warning:
            rate = missing_cnt / total
            findings.append(
                {
                    "check_type": "missing_values",
                    "feature_name": feat,
                    "severity": "critical" if rate >= missing_critical else "warning",
                    "affected_count": missing_cnt,
                    "total_count": total,
                    "affected_rate": round(rate, 5),
                    "sample_details": {"null_or_empty_count": missing_cnt},
                    "recommendation": f"Null rate on '{feat}' reached {rate:.1%}. Verify upstream joins and imputation.",
                    "datadoctor_code": "DD_MISSING_VALUE",
                }
            )

        if type_err_cnt > 0:
            rate = type_err_cnt / total
            findings.append(
                {
                    "check_type": "type_mismatch",
                    "feature_name": feat,
                    "severity": "critical" if rate >= 0.05 else "warning",
                    "affected_count": type_err_cnt,
                    "total_count": total,
                    "affected_rate": round(rate, 5),
                    "sample_details": {"expected_type": dtype},
                    "recommendation": f"Expected {dtype} values for '{feat}', but received incompatible types in {type_err_cnt} events.",
                    "datadoctor_code": "DD_TYPE_MISMATCH",
                }
            )

        if inf_cnt > 0:
            rate = inf_cnt / total
            findings.append(
                {
                    "check_type": "infinite_value",
                    "feature_name": feat,
                    "severity": "critical",
                    "affected_count": inf_cnt,
                    "total_count": total,
                    "affected_rate": round(rate, 5),
                    "sample_details": {"infinite_count": inf_cnt},
                    "recommendation": f"Guard against division-by-zero in feature transform generating '{feat}'.",
                    "datadoctor_code": "DD_INFINITE_VALUE",
                }
            )

        if range_err_cnt > 0 and (range_err_cnt / total) >= 0.02:
            rate = range_err_cnt / total
            findings.append(
                {
                    "check_type": "range_violation",
                    "feature_name": feat,
                    "severity": "critical" if rate >= 0.15 else "warning",
                    "affected_count": range_err_cnt,
                    "total_count": total,
                    "affected_rate": round(rate, 5),
                    "sample_details": {
                        "expected_min": round(float(min_v), 4) if min_v is not None else None,
                        "expected_max": round(float(max_v), 4) if max_v is not None else None,
                        "sample_values": range_samples,
                    },
                    "recommendation": f"Inspect outliers or unit-scaling bugs in '{feat}' ({range_err_cnt} out-of-range values).",
                    "datadoctor_code": "DD_RANGE_VIOLATION",
                }
            )

        if unknown_cat_cnt > 0:
            rate = unknown_cat_cnt / total
            findings.append(
                {
                    "check_type": "unknown_category",
                    "feature_name": feat,
                    "severity": "critical" if rate >= 0.15 else "warning",
                    "affected_count": unknown_cat_cnt,
                    "total_count": total,
                    "affected_rate": round(rate, 5),
                    "sample_details": {"unseen_values": sorted(unknown_samples)},
                    "recommendation": (
                        f"Unseen category values {sorted(unknown_samples)[:5]} appeared in '{feat}'. "
                        "Confirm encoder fallback handling and review product/taxonomy updates."
                    ),
                    "datadoctor_code": "DD_UNKNOWN_CATEGORY",
                }
            )

    return findings
