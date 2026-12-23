"""Prediction output & confidence drift monitoring.

Explicitly distinguishes prediction distribution shift from verified accuracy degradation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app.monitoring.drift import (
    DriftThresholds,
    _bin_numerical_with_edges,
    compute_js_divergence,
    compute_psi,
)


PREDICTION_DRIFT_NOTE = (
    "Prediction drift measures shifts in model outputs or confidence scores. "
    "It signals changing input populations or scoring behavior, but does NOT by itself "
    "prove accuracy degradation — verified ground-truth labels are required to confirm performance loss."
)


def evaluate_prediction_drift(
    model_type: str,
    baseline_pred_profile: dict[str, Any],
    baseline_df: pd.DataFrame | None,
    current_predictions: pd.Series,
    current_confidences: pd.Series | None,
    thresholds: DriftThresholds,
) -> dict[str, Any]:
    """Compare current prediction & confidence distributions against baseline profile."""
    clean_preds = current_predictions.dropna()
    n_cur = int(clean_preds.size)

    output_profile = baseline_pred_profile.get("output", {})
    conf_profile = baseline_pred_profile.get("confidence", {})
    n_base = int(output_profile.get("count", 0))

    # Confidence statistics
    mean_conf_base = conf_profile.get("mean")
    mean_conf_cur: float | None = None
    low_conf_rate: float | None = None
    confidence_dist: dict[str, Any] = {}

    if current_confidences is not None:
        conf_arr = pd.to_numeric(current_confidences, errors="coerce").dropna().to_numpy(dtype=float)
        if conf_arr.size > 0:
            mean_conf_cur = round(float(np.mean(conf_arr)), 5)
            low_conf_rate = round(float(np.mean(conf_arr < 0.60)), 5)
            edges = np.linspace(0.0, 1.0, 11)
            cur_c, _ = np.histogram(conf_arr, bins=edges)
            base_c_props = conf_profile.get("proportions", [])
            confidence_dist = {
                "bins": [round(float(e), 2) for e in edges.tolist()],
                "current_counts": [int(x) for x in cur_c.tolist()],
                "current_proportions": [round(float(x / conf_arr.size), 5) for x in cur_c.tolist()],
                "baseline_bins": conf_profile.get("bins", []),
                "baseline_proportions": base_c_props,
            }

    if n_cur < thresholds.min_sample_size or n_base < thresholds.min_sample_size:
        return {
            "method": "prediction_drift",
            "statistic": None,
            "p_value": None,
            "psi": None,
            "js_divergence": None,
            "positive_rate_baseline": baseline_pred_profile.get("positive_rate"),
            "positive_rate_current": None,
            "mean_confidence_baseline": mean_conf_base,
            "mean_confidence_current": mean_conf_cur,
            "low_confidence_rate": low_conf_rate,
            "baseline_dist": output_profile,
            "current_dist": {},
            "confidence_dist": confidence_dist,
            "status": "insufficient_data",
            "explanation": (
                f"Insufficient predictions for drift comparison (current={n_cur}, baseline={n_base}, "
                f"min={thresholds.min_sample_size}). {PREDICTION_DRIFT_NOTE}"
            ),
        }

    if model_type == "regression":
        cur_vals = pd.to_numeric(clean_preds, errors="coerce").dropna().to_numpy(dtype=float)
        bins = output_profile.get("bins", [])
        base_props = output_profile.get("proportions", [])
        cur_counts, cur_props = _bin_numerical_with_edges(cur_vals, bins)
        psi = compute_psi(np.array(base_props), np.array(cur_props)) if len(base_props) == len(cur_props) else 0.0
        js = compute_js_divergence(np.array(base_props), np.array(cur_props)) if len(base_props) == len(cur_props) else 0.0

        ks_stat, p_val = None, None
        if baseline_df is not None:
            for col in ("prediction", "target", "actual"):
                if col in baseline_df.columns:
                    b_vals = pd.to_numeric(baseline_df[col], errors="coerce").dropna().to_numpy(dtype=float)
                    if b_vals.size >= thresholds.min_sample_size:
                        res = stats.ks_2samp(b_vals, cur_vals)
                        ks_stat, p_val = float(res.statistic), float(res.pvalue)
                    break

        status = (
            "critical"
            if psi >= thresholds.psi_critical or js >= thresholds.js_critical
            else "warning"
            if psi >= thresholds.psi_warning or js >= thresholds.js_warning
            else "healthy"
        )
        return {
            "method": "regression_output_psi_ks",
            "statistic": round(ks_stat, 5) if ks_stat is not None else round(psi, 5),
            "p_value": round(p_val, 6) if p_val is not None else None,
            "psi": round(psi, 5),
            "js_divergence": round(js, 5),
            "positive_rate_baseline": None,
            "positive_rate_current": None,
            "mean_confidence_baseline": None,
            "mean_confidence_current": None,
            "low_confidence_rate": None,
            "baseline_dist": output_profile,
            "current_dist": {
                "type": "numerical",
                "bins": bins,
                "counts": cur_counts,
                "proportions": cur_props,
                "mean": round(float(np.mean(cur_vals)), 5),
                "std": round(float(np.std(cur_vals, ddof=1)), 5) if cur_vals.size > 1 else 0.0,
                "median": round(float(np.median(cur_vals)), 5),
            },
            "confidence_dist": confidence_dist,
            "status": status,
            "explanation": (
                f"Regression output shift PSI={psi:.3f}, JS={js:.3f} "
                f"(mean {output_profile.get('mean', 0):.2f} -> {float(np.mean(cur_vals)):.2f}). "
                f"{PREDICTION_DRIFT_NOTE}"
            ),
        }

    # Classification prediction drift
    str_preds = clean_preds.astype(str)
    # Normalize "1.0" -> "1", "0.0" -> "0" for clean class alignment
    str_preds = str_preds.str.replace(r"\.0$", "", regex=True)

    base_cats = [str(c).replace(".0", "") for c in output_profile.get("categories", [])]
    base_counts_raw = output_profile.get("counts", [])
    base_map: dict[str, int] = {}
    for c, cnt in zip(base_cats, base_counts_raw):
        base_map[c] = base_map.get(c, 0) + int(cnt)

    cur_vc = str_preds.value_counts()
    all_classes = sorted(set(base_map.keys()) | set(cur_vc.index.tolist()))
    b_counts = [int(base_map.get(c, 0)) for c in all_classes]
    c_counts = [int(cur_vc.get(c, 0)) for c in all_classes]
    b_total = float(sum(b_counts)) or 1.0
    c_total = float(sum(c_counts)) or 1.0
    b_props = [round(x / b_total, 6) for x in b_counts]
    c_props = [round(x / c_total, 6) for x in c_counts]

    psi = compute_psi(np.array(b_props), np.array(c_props))
    js = compute_js_divergence(np.array(b_props), np.array(c_props))

    p_val: float | None = None
    stat_val = psi
    if len(all_classes) >= 2:
        try:
            chi2_val, p, _, expected = stats.chi2_contingency(np.array([b_counts, c_counts], dtype=float))
            if float(np.mean(expected >= 5.0)) >= 0.80:
                stat_val, p_val = float(chi2_val), float(p)
        except ValueError:
            pass

    pos_rate_base = baseline_pred_profile.get("positive_rate")
    pos_rate_cur: float | None = None
    if model_type == "binary_classification":
        pos_rate_cur = round(float(str_preds.isin({"1", "true", "True", "yes", "positive"}).mean()), 5)

    # Confidence shift check
    conf_drop = (
        (mean_conf_base is not None and mean_conf_cur is not None and (mean_conf_base - mean_conf_cur) >= 0.08)
        or (low_conf_rate is not None and low_conf_rate >= 0.30)
    )

    if psi >= thresholds.psi_critical or js >= thresholds.js_critical:
        status = "critical"
    elif psi >= thresholds.psi_warning or js >= thresholds.js_warning or conf_drop:
        status = "warning"
    else:
        status = "healthy"

    shift_detail = f"Class distribution PSI={psi:.3f}, JS={js:.3f}."
    if pos_rate_base is not None and pos_rate_cur is not None:
        shift_detail += f" Positive rate shifted from {pos_rate_base:.1%} to {pos_rate_cur:.1%}."
    if mean_conf_base is not None and mean_conf_cur is not None:
        shift_detail += f" Mean confidence: {mean_conf_base:.3f} -> {mean_conf_cur:.3f}."

    return {
        "method": "classification_output_psi_chi2",
        "statistic": round(stat_val, 5),
        "p_value": round(p_val, 6) if p_val is not None else None,
        "psi": round(psi, 5),
        "js_divergence": round(js, 5),
        "positive_rate_baseline": round(float(pos_rate_base), 5) if pos_rate_base is not None else None,
        "positive_rate_current": pos_rate_cur,
        "mean_confidence_baseline": round(float(mean_conf_base), 5) if mean_conf_base is not None else None,
        "mean_confidence_current": mean_conf_cur,
        "low_confidence_rate": low_conf_rate,
        "baseline_dist": {
            "type": "categorical",
            "categories": all_classes,
            "counts": b_counts,
            "proportions": b_props,
        },
        "current_dist": {
            "type": "categorical",
            "categories": all_classes,
            "counts": c_counts,
            "proportions": c_props,
        },
        "confidence_dist": confidence_dist,
        "status": status,
        "explanation": f"{shift_detail} {PREDICTION_DRIFT_NOTE}",
    }
