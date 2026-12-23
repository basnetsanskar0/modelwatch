"""Statistical data drift detection engine.

Implements method selection by feature type and sample size:
- Numerical features: PSI, two-sample Kolmogorov-Smirnov test, Jensen-Shannon divergence,
  and normalized Wasserstein (Earth Mover's) distance.
- Categorical features: PSI (with <UNKNOWN> bucket), Jensen-Shannon divergence, and
  Chi-square contingency test ONLY when expected frequency assumptions are satisfied.
- Multiple comparisons: Benjamini-Hochberg FDR or Bonferroni p-value adjustment.
- Clear separation between statistical significance (adjusted p-value) and practical
  importance (effect size thresholds), plus strict minimum-sample gating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

EPS = 1e-6


@dataclass
class DriftThresholds:
    min_sample_size: int = 30
    psi_warning: float = 0.10
    psi_critical: float = 0.25
    ks_alpha: float = 0.05
    js_warning: float = 0.10
    js_critical: float = 0.20
    multiple_testing_correction: str = "fdr_bh"  # fdr_bh | bonferroni | none


def compute_psi(expected_probs: np.ndarray, actual_probs: np.ndarray) -> float:
    """Population Stability Index with epsilon smoothing."""
    e = np.clip(np.asarray(expected_probs, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual_probs, dtype=float), EPS, None)
    e = e / e.sum()
    a = a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def compute_js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon distance/divergence bounded in [0, 1] (base-2)."""
    p_arr = np.clip(np.asarray(p, dtype=float), 0.0, None)
    q_arr = np.clip(np.asarray(q, dtype=float), 0.0, None)
    if p_arr.sum() <= 0 or q_arr.sum() <= 0:
        return 0.0
    p_norm = p_arr / p_arr.sum()
    q_norm = q_arr / q_arr.sum()
    dist = float(jensenshannon(p_norm, q_norm, base=2.0))
    if not np.isfinite(dist):
        return 0.0
    return dist


def adjust_p_values(p_values: list[float | None], method: str = "fdr_bh") -> list[float | None]:
    """Adjust p-values for multiple hypothesis testing across features."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    adjusted: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return adjusted

    if method == "none":
        for i, p in indexed:
            adjusted[i] = float(p)
        return adjusted

    if method == "bonferroni":
        for i, p in indexed:
            adjusted[i] = float(min(1.0, p * m))
        return adjusted

    # Benjamini-Hochberg FDR step-up procedure
    sorted_items = sorted(indexed, key=lambda x: x[1])
    raw_adj = [0.0] * m
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        p = sorted_items[rank_idx][1]
        val = min(prev, p * m / rank)
        raw_adj[rank_idx] = min(1.0, val)
        prev = raw_adj[rank_idx]

    for (orig_idx, _), adj_p in zip(sorted_items, raw_adj):
        adjusted[orig_idx] = float(adj_p)

    return adjusted


def _bin_numerical_with_edges(values: np.ndarray, bin_edges: list[float]) -> tuple[list[int], list[float]]:
    """Bin production numerical values onto baseline bin edges (capturing tails into first/last bin)."""
    if len(bin_edges) < 2:
        return [int(values.size)], [1.0]
    edges = np.asarray(bin_edges, dtype=float).copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    counts, _ = np.histogram(values, bins=edges)
    total = float(counts.sum()) or 1.0
    return [int(c) for c in counts.tolist()], [round(float(c / total), 6) for c in counts.tolist()]


def evaluate_numerical_feature_drift(
    feature_name: str,
    baseline_values: np.ndarray | None,
    baseline_profile: dict[str, Any],
    current_values: np.ndarray,
    thresholds: DriftThresholds,
) -> dict[str, Any]:
    """Compute drift metrics for a numerical feature."""
    clean_cur = current_values[np.isfinite(current_values)]
    baseline_n = int(baseline_profile.get("count", 0))
    current_n = int(clean_cur.size)

    bins = baseline_profile.get("bins", [])
    base_props = baseline_profile.get("proportions", [])
    base_counts = baseline_profile.get("counts", [])

    cur_counts, cur_props = _bin_numerical_with_edges(clean_cur, bins) if current_n > 0 and len(bins) >= 2 else ([], [])

    baseline_dist = {
        "type": "numerical",
        "bins": bins,
        "counts": base_counts,
        "proportions": base_props,
        "mean": baseline_profile.get("mean"),
        "std": baseline_profile.get("std"),
        "median": baseline_profile.get("median"),
    }
    current_dist = {
        "type": "numerical",
        "bins": bins,
        "counts": cur_counts,
        "proportions": cur_props,
        "mean": float(np.mean(clean_cur)) if current_n > 0 else None,
        "std": float(np.std(clean_cur, ddof=1)) if current_n > 1 else (0.0 if current_n == 1 else None),
        "median": float(np.median(clean_cur)) if current_n > 0 else None,
    }

    if current_n < thresholds.min_sample_size or baseline_n < thresholds.min_sample_size:
        return {
            "feature_name": feature_name,
            "feature_type": "numerical",
            "method": "psi_ks_wasserstein",
            "statistic": None,
            "p_value": None,
            "adjusted_p_value": None,
            "psi": None,
            "js_divergence": None,
            "wasserstein": None,
            "threshold": thresholds.psi_warning,
            "sample_size": current_n,
            "baseline_sample_size": baseline_n,
            "statistically_significant": False,
            "practically_significant": False,
            "status": "insufficient_data",
            "baseline_dist": baseline_dist,
            "current_dist": current_dist,
            "explanation": (
                f"Insufficient samples for reliable drift detection "
                f"(current={current_n}, baseline={baseline_n}, minimum required={thresholds.min_sample_size})."
            ),
        }

    psi_val = compute_psi(np.array(base_props), np.array(cur_props)) if len(base_props) == len(cur_props) and len(base_props) > 0 else 0.0
    js_val = compute_js_divergence(np.array(base_props), np.array(cur_props)) if len(base_props) == len(cur_props) and len(base_props) > 0 else 0.0

    ks_stat: float | None = None
    p_val: float | None = None
    wasserstein_norm: float | None = None

    if baseline_values is not None:
        clean_base = baseline_values[np.isfinite(baseline_values)]
        if clean_base.size >= thresholds.min_sample_size:
            ks_res = stats.ks_2samp(clean_base, clean_cur)
            ks_stat = float(ks_res.statistic)
            p_val = float(ks_res.pvalue)
            w_raw = float(stats.wasserstein_distance(clean_base, clean_cur))
            base_std = float(np.std(clean_base, ddof=1)) if clean_base.size > 1 else 0.0
            wasserstein_norm = w_raw / base_std if base_std > EPS else w_raw

    return {
        "feature_name": feature_name,
        "feature_type": "numerical",
        "method": "psi_ks_wasserstein" if ks_stat is not None else "psi_js",
        "statistic": ks_stat if ks_stat is not None else psi_val,
        "p_value": p_val,
        "adjusted_p_value": p_val,  # Updated after FDR pass
        "psi": round(psi_val, 5),
        "js_divergence": round(js_val, 5),
        "wasserstein": round(wasserstein_norm, 5) if wasserstein_norm is not None else None,
        "threshold": thresholds.psi_warning,
        "sample_size": current_n,
        "baseline_sample_size": baseline_n,
        "statistically_significant": False,
        "practically_significant": False,
        "status": "healthy",
        "baseline_dist": baseline_dist,
        "current_dist": current_dist,
        "explanation": "",
    }


def evaluate_categorical_feature_drift(
    feature_name: str,
    baseline_profile: dict[str, Any],
    current_series: pd.Series,
    thresholds: DriftThresholds,
) -> dict[str, Any]:
    """Compute drift metrics for a categorical feature with chi-square assumption checks."""
    clean_cur = current_series.dropna().astype(str)
    baseline_n = int(baseline_profile.get("count", 0))
    current_n = int(clean_cur.size)

    base_cats: list[str] = list(baseline_profile.get("categories", []))
    base_counts_map = dict(zip(base_cats, baseline_profile.get("counts", [])))

    cur_vc = clean_cur.value_counts()
    unknown_cats = [c for c in cur_vc.index if c not in base_counts_map]
    all_cats = list(base_cats)
    if unknown_cats:
        all_cats.append("<UNKNOWN>")

    base_aligned_counts = [int(base_counts_map.get(c, 0)) for c in all_cats]
    cur_aligned_counts = []
    for c in all_cats:
        if c == "<UNKNOWN>":
            cur_aligned_counts.append(int(sum(cur_vc[u] for u in unknown_cats)))
        else:
            cur_aligned_counts.append(int(cur_vc.get(c, 0)))

    base_total = float(sum(base_aligned_counts)) or 1.0
    cur_total = float(sum(cur_aligned_counts)) or 1.0
    base_props = [round(c / base_total, 6) for c in base_aligned_counts]
    cur_props = [round(c / cur_total, 6) for c in cur_aligned_counts]

    baseline_dist = {
        "type": "categorical",
        "categories": all_cats,
        "counts": base_aligned_counts,
        "proportions": base_props,
    }
    current_dist = {
        "type": "categorical",
        "categories": all_cats,
        "counts": cur_aligned_counts,
        "proportions": cur_props,
        "unknown_categories": unknown_cats[:20],
    }

    if current_n < thresholds.min_sample_size or baseline_n < thresholds.min_sample_size:
        return {
            "feature_name": feature_name,
            "feature_type": "categorical",
            "method": "psi_js_chi2",
            "statistic": None,
            "p_value": None,
            "adjusted_p_value": None,
            "psi": None,
            "js_divergence": None,
            "wasserstein": None,
            "threshold": thresholds.psi_warning,
            "sample_size": current_n,
            "baseline_sample_size": baseline_n,
            "statistically_significant": False,
            "practically_significant": False,
            "status": "insufficient_data",
            "baseline_dist": baseline_dist,
            "current_dist": current_dist,
            "explanation": (
                f"Insufficient samples for reliable categorical drift test "
                f"(current={current_n}, baseline={baseline_n}, min={thresholds.min_sample_size})."
            ),
        }

    psi_val = compute_psi(np.array(base_props), np.array(cur_props))
    js_val = compute_js_divergence(np.array(base_props), np.array(cur_props))

    # Chi-square test ONLY when contingency table has >= 2 active categories and >= 80% expected cells >= 5
    chi2_stat: float | None = None
    p_val: float | None = None
    method = "psi_js"

    contingency = np.array([base_aligned_counts, cur_aligned_counts], dtype=float)
    non_zero_cols = contingency.sum(axis=0) > 0
    contingency = contingency[:, non_zero_cols]

    if contingency.shape[1] >= 2:
        try:
            chi2_val, p, _dof, expected = stats.chi2_contingency(contingency)
            assumptions_met = float(np.mean(expected >= 5.0)) >= 0.80 and float(np.min(expected)) >= 1.0
            if assumptions_met and np.isfinite(chi2_val) and np.isfinite(p):
                chi2_stat = float(chi2_val)
                p_val = float(p)
                method = "psi_js_chi2"
        except ValueError:
            pass

    return {
        "feature_name": feature_name,
        "feature_type": "categorical",
        "method": method,
        "statistic": round(chi2_stat, 5) if chi2_stat is not None else round(psi_val, 5),
        "p_value": p_val,
        "adjusted_p_value": p_val,
        "psi": round(psi_val, 5),
        "js_divergence": round(js_val, 5),
        "wasserstein": None,
        "threshold": thresholds.psi_warning,
        "sample_size": current_n,
        "baseline_sample_size": baseline_n,
        "statistically_significant": False,
        "practically_significant": False,
        "status": "healthy",
        "baseline_dist": baseline_dist,
        "current_dist": current_dist,
        "explanation": "",
    }


def evaluate_dataset_drift(
    baseline_df: pd.DataFrame | None,
    baseline_profiles: dict[str, Any],
    feature_types: dict[str, str],
    current_df: pd.DataFrame,
    thresholds: DriftThresholds,
) -> list[dict[str, Any]]:
    """Run feature-level drift detection across all monitored features with FDR correction."""
    results: list[dict[str, Any]] = []

    for feat, ftype in feature_types.items():
        profile = baseline_profiles.get(feat)
        if not profile:
            continue

        if feat not in current_df.columns:
            results.append(
                {
                    "feature_name": feat,
                    "feature_type": ftype,
                    "method": "missing_feature",
                    "statistic": None,
                    "p_value": None,
                    "adjusted_p_value": None,
                    "psi": None,
                    "js_divergence": None,
                    "wasserstein": None,
                    "threshold": thresholds.psi_warning,
                    "sample_size": 0,
                    "baseline_sample_size": int(profile.get("count", 0)),
                    "statistically_significant": False,
                    "practically_significant": False,
                    "status": "insufficient_data",
                    "baseline_dist": profile,
                    "current_dist": {"type": ftype, "counts": [], "proportions": []},
                    "explanation": f"Feature '{feat}' is completely absent from production events in this window.",
                }
            )
            continue

        if ftype == "numerical":
            base_vals = (
                pd.to_numeric(baseline_df[feat], errors="coerce").to_numpy(dtype=float)
                if baseline_df is not None and feat in baseline_df.columns
                else None
            )
            cur_vals = pd.to_numeric(current_df[feat], errors="coerce").to_numpy(dtype=float)
            res = evaluate_numerical_feature_drift(feat, base_vals, profile, cur_vals, thresholds)
        else:
            res = evaluate_categorical_feature_drift(feat, profile, current_df[feat], thresholds)
        results.append(res)

    # Apply multiple-testing correction across all tested features
    raw_pvals = [r["p_value"] for r in results]
    adj_pvals = adjust_p_values(raw_pvals, method=thresholds.multiple_testing_correction)

    for res, adj_p in zip(results, adj_pvals):
        if res["status"] == "insufficient_data":
            continue

        res["adjusted_p_value"] = round(adj_p, 6) if adj_p is not None else None
        if res["p_value"] is not None:
            res["p_value"] = round(res["p_value"], 6)

        psi = res["psi"] or 0.0
        js = res["js_divergence"] or 0.0
        wass = res["wasserstein"] or 0.0

        stat_sig = (adj_p is not None and adj_p < thresholds.ks_alpha)
        prac_critical = (psi >= thresholds.psi_critical) or (js >= thresholds.js_critical) or (wass >= 0.50)
        prac_warning = (psi >= thresholds.psi_warning) or (js >= thresholds.js_warning) or (wass >= 0.25)

        res["statistically_significant"] = stat_sig
        res["practically_significant"] = prac_warning or prac_critical

        # Distinguish practical importance from tiny statistically significant shifts on large samples
        if prac_critical and (stat_sig or res["p_value"] is None or psi >= thresholds.psi_critical):
            res["status"] = "critical"
            res["explanation"] = (
                f"Substantial distribution shift detected (PSI={psi:.3f}, JS={js:.3f}"
                + (f", adj p={adj_p:.4g}" if adj_p is not None else "")
                + "). Both effect size and threshold indicate critical drift."
            )
        elif prac_warning:
            res["status"] = "warning"
            res["explanation"] = (
                f"Moderate distribution shift detected (PSI={psi:.3f}, JS={js:.3f}"
                + (f", adj p={adj_p:.4g}" if adj_p is not None else "")
                + "). Monitor trend or inspect upstream feature pipeline."
            )
        elif stat_sig:
            res["status"] = "healthy"
            res["explanation"] = (
                f"Statistically significant difference (adj p={adj_p:.4g}) but negligible practical effect size "
                f"(PSI={psi:.3f} < {thresholds.psi_warning}). Treated as healthy to avoid large-sample false alarms."
            )
        else:
            res["status"] = "healthy"
            res["explanation"] = (
                f"Distribution aligns with reference baseline (PSI={psi:.3f}, JS={js:.3f})."
            )

    return results
