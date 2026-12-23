"""SHAP explainability engine with honest statistical fallback when model artifacts are unavailable.

Caveats surfaced everywhere in API responses:
- SHAP values measure observational feature attribution relative to a background dataset,
  NOT causal effect.
- Correlated features can split attribution mass across proxies.
- When no serialized model artifact is registered, ModelWatch NEVER fabricates SHAP values;
  instead it returns statistical correlation & drift-impact diagnostics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

SHAP_LIMITATIONS = [
    "SHAP attributions reflect how the model weighted features relative to a background distribution — they do NOT prove real-world causation.",
    "Strongly correlated input features can share or shift attribution weight unpredictably.",
    "Local explanations describe a single prediction's deviation from the model's expected base value and may not generalize across cohorts.",
]


def _extract_pipeline_parts(model_obj: Any):
    """Unwrap sklearn Pipeline(preprocess, estimator) if present."""
    if hasattr(model_obj, "named_steps"):
        steps = list(model_obj.named_steps.items())
        estimator = steps[-1][1]
        preprocessor = model_obj[:-1] if len(steps) > 1 else None
        return preprocessor, estimator
    return None, model_obj


def _get_transformed_feature_names(preprocessor: Any, raw_columns: list[str]) -> list[str]:
    if preprocessor is None:
        return list(raw_columns)
    try:
        names = preprocessor.get_feature_names_out()
        return [str(n) for n in names]
    except Exception:
        return list(raw_columns)


def _aggregate_to_raw_features(
    raw_columns: list[str],
    transformed_names: list[str],
    shap_values_matrix: np.ndarray,
) -> dict[str, np.ndarray]:
    """Sum one-hot / transformed SHAP columns back onto their parent raw feature names."""
    grouped: dict[str, np.ndarray] = {col: np.zeros(shap_values_matrix.shape[0], dtype=float) for col in raw_columns}

    for j, tname in enumerate(transformed_names):
        # ColumnTransformer prefixes like "num__monthly_charges" or "cat__contract_type_monthly"
        cleaned = tname.split("__", 1)[-1]
        matched_col = None
        # Match longest raw column prefix so "contract_type" matches "contract_type_monthly"
        for col in sorted(raw_columns, key=len, reverse=True):
            if cleaned == col or cleaned.startswith(f"{col}_"):
                matched_col = col
                break
        if matched_col is not None:
            grouped[matched_col] += shap_values_matrix[:, j]

    return grouped


def _normalize_shap_array(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across binary/multiclass/regression TreeExplainer variants to 2D (n_samples, n_features)."""
    if isinstance(raw_shap, list):
        # Older SHAP binary/multiclass list of arrays -> take positive class (idx 1) or mean abs
        arr = np.asarray(raw_shap[1] if len(raw_shap) == 2 else raw_shap[0], dtype=float)
        return arr
    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        # (n_samples, n_features, n_classes) -> take class 1 for binary, or mean abs for multiclass
        if arr.shape[2] == 2:
            return arr[:, :, 1]
        return np.mean(arr, axis=2)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return arr


def _normalize_base_value(expected_value: Any) -> float:
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        arr = np.asarray(expected_value, dtype=float).ravel()
        return float(arr[1] if arr.size == 2 else arr[0])
    return float(expected_value)


def compute_global_explanations(
    artifact_path: str | None,
    feature_columns: list[str],
    sample_df: pd.DataFrame,
    prediction_series: pd.Series | None = None,
    feature_drift_map: dict[str, float] | None = None,
    max_samples: int = 200,
) -> dict[str, Any]:
    """Compute global SHAP feature importance if artifact exists, else statistical diagnostics."""
    if sample_df.empty or not feature_columns:
        return {
            "mode": "unavailable",
            "artifact_available": False,
            "reason": "No prediction feature samples available for explanation.",
            "global_importance": [],
            "limitations": SHAP_LIMITATIONS,
        }

    cols = [c for c in feature_columns if c in sample_df.columns]
    df_eval = sample_df[cols].head(max_samples).copy()

    # Try real SHAP on attached artifact
    if artifact_path and Path(artifact_path).exists():
        try:
            import shap

            model_obj = joblib.load(artifact_path)
            preprocessor, estimator = _extract_pipeline_parts(model_obj)

            X_trans = preprocessor.transform(df_eval) if preprocessor is not None else df_eval.to_numpy()
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
            X_trans = np.asarray(X_trans, dtype=float)
            t_names = _get_transformed_feature_names(preprocessor, cols)

            try:
                explainer = shap.TreeExplainer(estimator)
                raw_sv = explainer.shap_values(X_trans)
            except Exception:
                explainer = shap.LinearExplainer(estimator, X_trans)
                raw_sv = explainer.shap_values(X_trans)

            sv_2d = _normalize_shap_array(raw_sv)
            grouped = _aggregate_to_raw_features(cols, t_names, sv_2d)

            importance_rows = []
            for feat, vals in grouped.items():
                importance_rows.append(
                    {
                        "feature": feat,
                        "mean_abs_shap": round(float(np.mean(np.abs(vals))), 5),
                        "mean_signed_shap": round(float(np.mean(vals)), 5),
                        "drift_psi": (feature_drift_map or {}).get(feat),
                    }
                )
            importance_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

            return {
                "mode": "shap",
                "artifact_available": True,
                "explainer_type": type(explainer).__name__,
                "sample_count": int(len(df_eval)),
                "base_value": round(_normalize_base_value(explainer.expected_value), 5),
                "global_importance": importance_rows,
                "limitations": SHAP_LIMITATIONS,
            }
        except Exception as exc:
            # Fall through honestly to statistical fallback with error note
            fallback_reason = f"SHAP computation unavailable for this artifact ({exc}). Showing statistical sensitivity diagnostics instead."
    else:
        fallback_reason = (
            "No serialized model artifact is attached to this model version (prediction-only monitoring mode). "
            "Showing transparent statistical association with model outputs rather than fabricated SHAP values."
        )

    # Honest statistical fallback: association between features and predictions
    stat_rows = []
    if prediction_series is not None:
        pred_num = pd.to_numeric(prediction_series.iloc[: len(df_eval)], errors="coerce")
        for feat in cols:
            s = df_eval[feat]
            assoc = 0.0
            if pd.api.types.is_numeric_dtype(s):
                valid = pd.DataFrame({"x": pd.to_numeric(s, errors="coerce"), "y": pred_num}).dropna()
                if len(valid) >= 5 and valid["x"].std() > 0 and valid["y"].std() > 0:
                    assoc = abs(float(valid["x"].corr(valid["y"], method="spearman")))
            else:
                # Eta-squared (variance explained across categories)
                valid = pd.DataFrame({"x": s.astype(str), "y": pred_num}).dropna()
                if len(valid) >= 5 and valid["y"].var() > 0:
                    overall_mean = valid["y"].mean()
                    ss_between = sum(
                        len(grp) * (grp["y"].mean() - overall_mean) ** 2 for _, grp in valid.groupby("x")
                    )
                    ss_total = float(((valid["y"] - overall_mean) ** 2).sum())
                    assoc = float(np.sqrt(max(0.0, ss_between / ss_total))) if ss_total > 0 else 0.0
            stat_rows.append(
                {
                    "feature": feat,
                    "statistical_association": round(assoc if np.isfinite(assoc) else 0.0, 5),
                    "drift_psi": (feature_drift_map or {}).get(feat),
                }
            )
    stat_rows.sort(key=lambda r: r["statistical_association"], reverse=True)

    return {
        "mode": "statistical_fallback",
        "artifact_available": False,
        "reason": fallback_reason,
        "sample_count": int(len(df_eval)),
        "global_importance": stat_rows,
        "limitations": [
            "Statistical feature-output association (Spearman |r| / correlation ratio) is NOT a model-internal SHAP attribution.",
            "Attach a compatible scikit-learn model artifact to enable true TreeSHAP or LinearSHAP explanations.",
        ],
    }


def compute_local_explanation(
    artifact_path: str | None,
    feature_columns: list[str],
    input_features: dict[str, Any],
    background_df: pd.DataFrame | None = None,
    prediction_value: Any = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """Compute individual prediction SHAP contributions or transparent statistical context."""
    if not artifact_path or not Path(artifact_path).exists():
        return {
            "mode": "statistical_fallback",
            "artifact_available": False,
            "prediction": prediction_value,
            "confidence": confidence,
            "reason": (
                "Model artifact is not attached to this version. Individual SHAP values cannot be computed without "
                "access to model parameters. Inspecting raw feature z-scores vs baseline instead."
            ),
            "contributions": _compute_baseline_zscores(feature_columns, input_features, background_df),
            "limitations": SHAP_LIMITATIONS,
        }

    try:
        import shap

        model_obj = joblib.load(artifact_path)
        preprocessor, estimator = _extract_pipeline_parts(model_obj)

        row_data = {c: input_features.get(c, None) for c in feature_columns}
        row_df = pd.DataFrame([row_data])

        X_row = preprocessor.transform(row_df) if preprocessor is not None else row_df.to_numpy()
        if hasattr(X_row, "toarray"):
            X_row = X_row.toarray()
        X_row = np.asarray(X_row, dtype=float)
        t_names = _get_transformed_feature_names(preprocessor, feature_columns)

        try:
            explainer = shap.TreeExplainer(estimator)
            raw_sv = explainer.shap_values(X_row)
        except Exception:
            if background_df is not None and not background_df.empty:
                bg = background_df[[c for c in feature_columns if c in background_df.columns]].head(100)
                X_bg = preprocessor.transform(bg) if preprocessor is not None else bg.to_numpy()
                if hasattr(X_bg, "toarray"):
                    X_bg = X_bg.toarray()
                explainer = shap.LinearExplainer(estimator, np.asarray(X_bg, dtype=float))
            else:
                explainer = shap.LinearExplainer(estimator, X_row)
            raw_sv = explainer.shap_values(X_row)

        sv_2d = _normalize_shap_array(raw_sv)
        grouped = _aggregate_to_raw_features(feature_columns, t_names, sv_2d)

        contributions = []
        for feat in feature_columns:
            val = float(grouped[feat][0])
            contributions.append(
                {
                    "feature": feat,
                    "input_value": input_features.get(feat),
                    "shap_value": round(val, 5),
                    "direction": "positive" if val >= 0 else "negative",
                }
            )
        contributions.sort(key=lambda c: abs(c["shap_value"]), reverse=True)

        return {
            "mode": "shap",
            "artifact_available": True,
            "explainer_type": type(explainer).__name__,
            "base_value": round(_normalize_base_value(explainer.expected_value), 5),
            "prediction": prediction_value,
            "confidence": confidence,
            "contributions": contributions,
            "limitations": SHAP_LIMITATIONS,
        }
    except Exception as exc:
        return {
            "mode": "statistical_fallback",
            "artifact_available": False,
            "prediction": prediction_value,
            "confidence": confidence,
            "reason": f"Could not compute SHAP for this prediction ({exc}).",
            "contributions": _compute_baseline_zscores(feature_columns, input_features, background_df),
            "limitations": SHAP_LIMITATIONS,
        }


def _compute_baseline_zscores(
    feature_columns: list[str],
    input_features: dict[str, Any],
    background_df: pd.DataFrame | None,
) -> list[dict[str, Any]]:
    rows = []
    for feat in feature_columns:
        val = input_features.get(feat)
        z = None
        if background_df is not None and feat in background_df.columns:
            s = pd.to_numeric(background_df[feat], errors="coerce").dropna()
            if len(s) > 1 and s.std() > 0:
                try:
                    z = round((float(val) - float(s.mean())) / float(s.std()), 3)
                except (TypeError, ValueError):
                    z = None
        rows.append(
            {
                "feature": feat,
                "input_value": val,
                "baseline_zscore": z,
                "direction": "positive" if (z or 0) >= 0 else "negative",
            }
        )
    return rows
