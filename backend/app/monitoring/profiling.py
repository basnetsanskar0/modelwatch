"""Reference baseline dataset parsing, type inference, and statistical profiling."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_dataframe_from_bytes(content: bytes, fmt: str) -> pd.DataFrame:
    """Load CSV, Parquet, or JSON bytes into a pandas DataFrame."""
    fmt_lower = fmt.lower().strip(".")
    if fmt_lower == "csv":
        return pd.read_csv(io.BytesIO(content))
    if fmt_lower in ("parquet", "pq"):
        return pd.read_parquet(io.BytesIO(content))
    if fmt_lower == "json":
        try:
            return pd.read_json(io.BytesIO(content))
        except ValueError:
            return pd.read_json(io.BytesIO(content), lines=True)
    raise ValueError(f"Unsupported baseline format: {fmt}. Supported formats: csv, parquet, json.")


def load_dataframe_from_path(file_path: str | Path, fmt: str) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Baseline file not found: {path}")
    return load_dataframe_from_bytes(path.read_bytes(), fmt)


def infer_feature_types(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    schema_overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Infer whether each feature column is 'numerical' or 'categorical'."""
    reserved = {"prediction", "prediction_label", "target", "actual", "confidence", "timestamp", "prediction_id"}
    cols = feature_columns or [c for c in df.columns if c.lower() not in reserved]
    inferred: dict[str, str] = {}

    for col in cols:
        if col not in df.columns:
            continue
        if schema_overrides and col in schema_overrides and schema_overrides[col].get("dtype") in ("numerical", "categorical"):
            inferred[col] = schema_overrides[col]["dtype"]
            continue

        series = df[col].dropna()
        if series.empty:
            inferred[col] = "categorical"
            continue

        if pd.api.types.is_bool_dtype(series):
            inferred[col] = "categorical"
        elif pd.api.types.is_numeric_dtype(series):
            # Treat low-cardinality integer codes (<= 2 values like binary flags? keep numerical unless object/category)
            # Only treat as categorical if non-numeric or explicitly overridden; keeps continuous & discrete numeric clean
            inferred[col] = "numerical"
        else:
            inferred[col] = "categorical"

    return inferred


def compute_numerical_profile(values: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Build quantile bin edges, histogram counts, and summary statistics for a numerical feature."""
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return {
            "type": "numerical",
            "count": 0,
            "missing_count": int(values.size),
            "bins": [],
            "counts": [],
            "proportions": [],
        }

    # Quantile-based bin edges for stable PSI calculation, falling back to linear if constant/low-unique
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(clean, quantiles))
    if edges.size < 3:
        vmin, vmax = float(np.min(clean)), float(np.max(clean))
        if vmin == vmax:
            edges = np.array([vmin - 0.5, vmax + 0.5], dtype=float)
        else:
            edges = np.linspace(vmin, vmax, min(n_bins, 5) + 1)

    counts, bin_edges = np.histogram(clean, bins=edges)
    total = float(counts.sum()) or 1.0
    proportions = (counts / total).tolist()

    return {
        "type": "numerical",
        "count": int(clean.size),
        "missing_count": int(values.size - clean.size),
        "missing_rate": float((values.size - clean.size) / max(values.size, 1)),
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean, ddof=1)) if clean.size > 1 else 0.0,
        "min": float(np.min(clean)),
        "p05": float(np.quantile(clean, 0.05)),
        "p25": float(np.quantile(clean, 0.25)),
        "median": float(np.median(clean)),
        "p75": float(np.quantile(clean, 0.75)),
        "p95": float(np.quantile(clean, 0.95)),
        "max": float(np.max(clean)),
        "bins": [float(e) for e in bin_edges.tolist()],
        "counts": [int(c) for c in counts.tolist()],
        "proportions": [round(float(p), 6) for p in proportions],
    }


def compute_categorical_profile(series: pd.Series, top_k: int = 25) -> dict[str, Any]:
    """Compute category frequencies and proportions for a categorical feature."""
    total = len(series)
    missing_count = int(series.isna().sum())
    clean = series.dropna().astype(str)
    vc = clean.value_counts()

    if len(vc) > top_k:
        top = vc.iloc[:top_k]
        other_count = int(vc.iloc[top_k:].sum())
        categories = list(top.index) + ["__OTHER__"]
        counts = [int(c) for c in top.values] + [other_count]
    else:
        categories = [str(k) for k in vc.index]
        counts = [int(c) for c in vc.values]

    clean_total = float(clean.size) or 1.0
    proportions = [round(c / clean_total, 6) for c in counts]

    return {
        "type": "categorical",
        "count": int(clean.size),
        "missing_count": missing_count,
        "missing_rate": float(missing_count / max(total, 1)),
        "unique_count": int(clean.nunique()),
        "categories": categories,
        "counts": counts,
        "proportions": proportions,
    }


def profile_baseline_dataframe(
    df: pd.DataFrame,
    feature_types: dict[str, str],
    model_type: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate feature statistical profiles and baseline prediction profile."""
    feature_profiles: dict[str, Any] = {}
    for feat, ftype in feature_types.items():
        if feat not in df.columns:
            continue
        if ftype == "numerical":
            numeric_vals = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=float)
            feature_profiles[feat] = compute_numerical_profile(numeric_vals)
        else:
            feature_profiles[feat] = compute_categorical_profile(df[feat])

    prediction_profile: dict[str, Any] = {}
    pred_col = None
    for candidate in ("prediction", "prediction_label", "target", "actual"):
        if candidate in df.columns:
            pred_col = candidate
            break

    if pred_col is not None:
        if model_type == "regression":
            pred_vals = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(dtype=float)
            prediction_profile["output"] = compute_numerical_profile(pred_vals)
        else:
            prediction_profile["output"] = compute_categorical_profile(df[pred_col])
            if model_type == "binary_classification":
                clean_preds = df[pred_col].dropna().astype(str)
                pos = clean_preds.isin({"1", "1.0", "true", "True", "yes", "positive"}).mean() if len(clean_preds) else 0.0
                prediction_profile["positive_rate"] = float(pos)

    if "confidence" in df.columns:
        conf_vals = pd.to_numeric(df["confidence"], errors="coerce").to_numpy(dtype=float)
        prediction_profile["confidence"] = compute_numerical_profile(conf_vals)

    return feature_profiles, prediction_profile
