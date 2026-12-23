"""Optional Evidently adapter for cross-checking drift summaries when installed."""

from __future__ import annotations

from typing import Any

import pandas as pd


def run_evidently_drift_summary(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Run Evidently DataDriftPreset if available; gracefully report status otherwise."""
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except Exception:
        return {
            "available": False,
            "engine": "modelwatch-scipy-core",
            "note": "Evidently package not active in this runtime; native SciPy/NumPy engine is primary.",
        }

    common_cols = [c for c in feature_columns if c in reference_df.columns and c in current_df.columns]
    if not common_cols or len(reference_df) < 10 or len(current_df) < 10:
        return {"available": True, "executed": False, "reason": "Insufficient common columns or rows."}

    try:
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df[common_cols], current_data=current_df[common_cols])
        payload = report.as_dict()
        metrics_list = payload.get("metrics", [])
        summary = metrics_list[0].get("result", {}) if metrics_list else {}
        return {
            "available": True,
            "executed": True,
            "dataset_drift": summary.get("dataset_drift"),
            "share_of_drifted_columns": summary.get("share_of_drifted_columns"),
            "number_of_drifted_columns": summary.get("number_of_drifted_columns"),
        }
    except Exception as exc:
        return {"available": True, "executed": False, "error": str(exc)}
