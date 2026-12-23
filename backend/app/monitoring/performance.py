"""Verified ground-truth model performance monitoring.

Strict rule: When ground-truth labels are unavailable or below minimum evaluation count,
return status='unavailable' rather than fabricating metrics or equating confidence to accuracy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn import metrics as sk_metrics


def wilson_confidence_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for binomial proportions (accuracy, recall, etc.)."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 5), round(min(1.0, center + half), 5))


def _normalize_label(val: Any) -> str:
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def evaluate_performance(
    model_type: str,
    total_predictions: int,
    y_true_raw: list[Any],
    y_pred_raw: list[Any],
    confidences_raw: list[float | None] | None = None,
    primary_metric: str = "f1",
    warning_threshold: float = 0.78,
    critical_threshold: float = 0.70,
    min_labeled_samples: int = 10,
) -> dict[str, Any]:
    """Compute genuine classification or regression performance metrics from matched ground truth."""
    evaluated_count = len(y_true_raw)
    coverage = round(evaluated_count / max(total_predictions, 1), 5) if total_predictions > 0 else 0.0

    if evaluated_count < min_labeled_samples:
        return {
            "status": "unavailable",
            "evaluated_count": evaluated_count,
            "total_predictions": total_predictions,
            "ground_truth_coverage": coverage,
            "metrics": {},
            "confidence_intervals": {},
            "reason": (
                f"Ground-truth performance unavailable: {evaluated_count} labeled predictions available "
                f"(minimum {min_labeled_samples} required). Confidence scores are never substituted for accuracy."
            ),
        }

    if model_type == "regression":
        y_true = np.asarray([float(v) for v in y_true_raw], dtype=float)
        y_pred = np.asarray([float(v) for v in y_pred_raw], dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true, y_pred = y_true[mask], y_pred[mask]
        if y_true.size < min_labeled_samples:
            return {
                "status": "unavailable",
                "evaluated_count": int(y_true.size),
                "total_predictions": total_predictions,
                "ground_truth_coverage": coverage,
                "metrics": {},
                "confidence_intervals": {},
                "reason": "Insufficient finite labeled pairs for regression evaluation.",
            }

        mae = float(sk_metrics.mean_absolute_error(y_true, y_pred))
        rmse = float(math.sqrt(sk_metrics.mean_squared_error(y_true, y_pred)))
        r2 = float(sk_metrics.r2_score(y_true, y_pred))
        residuals = y_true - y_pred
        res_counts, res_edges = np.histogram(residuals, bins=12)

        # Standard error CI for MAE
        abs_err = np.abs(residuals)
        se_mae = float(np.std(abs_err, ddof=1) / math.sqrt(abs_err.size)) if abs_err.size > 1 else 0.0
        mae_ci = [round(max(0.0, mae - 1.96 * se_mae), 5), round(mae + 1.96 * se_mae, 5)]

        # Evaluate thresholds (for rmse/mae lower is better; for r2 higher is better)
        metric_val = {"r2": r2, "mae": mae, "rmse": rmse}.get(primary_metric, r2)
        if primary_metric in ("mae", "rmse"):
            status = (
                "critical"
                if metric_val >= critical_threshold
                else "warning"
                if metric_val >= warning_threshold
                else "healthy"
            )
        else:
            status = (
                "critical"
                if metric_val <= critical_threshold
                else "warning"
                if metric_val <= warning_threshold
                else "healthy"
            )

        return {
            "status": status,
            "evaluated_count": int(y_true.size),
            "total_predictions": total_predictions,
            "ground_truth_coverage": coverage,
            "metrics": {
                "mae": round(mae, 5),
                "rmse": round(rmse, 5),
                "r2": round(r2, 5),
                "residual_mean": round(float(np.mean(residuals)), 5),
                "residual_std": round(float(np.std(residuals, ddof=1)), 5) if residuals.size > 1 else 0.0,
                "residual_distribution": {
                    "bins": [round(float(e), 4) for e in res_edges.tolist()],
                    "counts": [int(c) for c in res_counts.tolist()],
                },
            },
            "confidence_intervals": {"mae_95": mae_ci},
        }

    # Classification (binary or multiclass)
    y_true_s = [_normalize_label(v) for v in y_true_raw]
    y_pred_s = [_normalize_label(v) for v in y_pred_raw]
    labels = sorted(set(y_true_s) | set(y_pred_s))

    avg_mode = "binary" if model_type == "binary_classification" and set(labels) <= {"0", "1"} else "weighted"
    pos_label = "1" if avg_mode == "binary" else None

    acc = float(sk_metrics.accuracy_score(y_true_s, y_pred_s))
    if avg_mode == "binary":
        prec = float(sk_metrics.precision_score(y_true_s, y_pred_s, pos_label=pos_label, zero_division=0))
        rec = float(sk_metrics.recall_score(y_true_s, y_pred_s, pos_label=pos_label, zero_division=0))
        f1 = float(sk_metrics.f1_score(y_true_s, y_pred_s, pos_label=pos_label, zero_division=0))
    else:
        prec = float(sk_metrics.precision_score(y_true_s, y_pred_s, average="weighted", zero_division=0))
        rec = float(sk_metrics.recall_score(y_true_s, y_pred_s, average="weighted", zero_division=0))
        f1 = float(sk_metrics.f1_score(y_true_s, y_pred_s, average="weighted", zero_division=0))

    cm = sk_metrics.confusion_matrix(y_true_s, y_pred_s, labels=labels).tolist()
    correct_count = sum(1 for a, b in zip(y_true_s, y_pred_s) if a == b)
    acc_ci = list(wilson_confidence_interval(correct_count, len(y_true_s)))

    roc_auc: float | None = None
    brier_score: float | None = None
    ece: float | None = None
    calibration_bins: list[dict[str, Any]] = []

    if model_type == "binary_classification" and confidences_raw is not None:
        # Derive positive-class probability from predicted label + confidence when confidence is P(predicted class)
        # Or if confidence is P(class=1), handle consistently: in our pipeline confidence is P(predicted) >= 0.5
        # or direct probability. Let's reconstruct P(y=1) cleanly when pred in {0,1}:
        valid_pairs = []
        for yt, yp, conf in zip(y_true_s, y_pred_s, confidences_raw):
            if conf is None or not math.isfinite(conf):
                continue
            y_bin = 1 if yt in ("1", "true", "True", "yes", "positive") else 0
            # Interpret confidence as probability of predicted class if conf >= 0.5 else direct prob
            if yp in ("1", "true", "True", "yes", "positive"):
                p_pos = float(np.clip(conf, 0.0, 1.0))
            else:
                p_pos = float(np.clip(1.0 - conf if conf >= 0.5 else conf, 0.0, 1.0))
            valid_pairs.append((y_bin, p_pos))

        if len(valid_pairs) >= min_labeled_samples:
            yb = np.array([p[0] for p in valid_pairs], dtype=int)
            pp = np.array([p[1] for p in valid_pairs], dtype=float)
            if len(set(yb.tolist())) == 2:
                roc_auc = round(float(sk_metrics.roc_auc_score(yb, pp)), 5)
            brier_score = round(float(sk_metrics.brier_score_loss(yb, pp)), 5)

            # 10-bin reliability / calibration curve + Expected Calibration Error (ECE)
            bin_edges = np.linspace(0.0, 1.0, 11)
            ece_accum = 0.0
            for idx in range(10):
                lo, hi = bin_edges[idx], bin_edges[idx + 1]
                mask = (pp >= lo) & (pp <= hi if idx == 9 else pp < hi)
                cnt = int(mask.sum())
                if cnt > 0:
                    mean_pred = float(pp[mask].mean())
                    frac_pos = float(yb[mask].mean())
                    ece_accum += (cnt / len(yb)) * abs(frac_pos - mean_pred)
                    calibration_bins.append(
                        {
                            "bin": f"{lo:.1f}-{hi:.1f}",
                            "mean_predicted_prob": round(mean_pred, 4),
                            "observed_positive_rate": round(frac_pos, 4),
                            "count": cnt,
                        }
                    )
            ece = round(float(ece_accum), 5)

    metrics_dict: dict[str, Any] = {
        "accuracy": round(acc, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "roc_auc": roc_auc,
        "brier_score": brier_score,
        "ece": ece,
        "confusion_matrix": {"labels": labels, "matrix": cm},
        "calibration_bins": calibration_bins,
    }

    primary_val = metrics_dict.get(primary_metric)
    if primary_val is None:
        primary_val = f1

    status = (
        "critical"
        if primary_val <= critical_threshold
        else "warning"
        if primary_val <= warning_threshold
        else "healthy"
    )

    return {
        "status": status,
        "evaluated_count": len(y_true_s),
        "total_predictions": total_predictions,
        "ground_truth_coverage": coverage,
        "metrics": metrics_dict,
        "confidence_intervals": {"accuracy_95": acc_ci},
    }
