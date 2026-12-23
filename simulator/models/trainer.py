"""Real scikit-learn training utilities for demo models (with joblib artifacts for real SHAP)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as sk_metrics
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def train_and_save_demo_model(
    slug: str,
    version: str,
    model_type: str,
    feature_schema: dict[str, dict[str, Any]],
    df: pd.DataFrame,
    artifacts_dir: Path,
    n_estimators: int = 80,
    max_depth: int = 7,
    random_state: int = 42,
) -> tuple[Path, dict[str, float], pd.DataFrame]:
    """Train a real scikit-learn Pipeline, persist artifact, and return (path, metrics, baseline_df)."""
    num_cols = [c for c, s in feature_schema.items() if s["dtype"] == "numerical"]
    cat_cols = [c for c, s in feature_schema.items() if s["dtype"] == "categorical"]
    feat_cols = num_cols + cat_cols

    X = df[feat_cols]
    y = df["target"]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.35,
        random_state=random_state,
        stratify=y if model_type != "regression" else None,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    if model_type == "regression":
        estimator = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=1,
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        )

    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)

    val_preds = pipeline.predict(X_val)
    baseline_df = X_val.copy().reset_index(drop=True)
    baseline_df["target"] = y_val.reset_index(drop=True)

    training_metrics: dict[str, float] = {}
    if model_type == "regression":
        baseline_df["prediction"] = np.round(val_preds, 2)
        training_metrics = {
            "mae": round(float(sk_metrics.mean_absolute_error(y_val, val_preds)), 4),
            "rmse": round(float(math.sqrt(sk_metrics.mean_squared_error(y_val, val_preds))), 4),
            "r2": round(float(sk_metrics.r2_score(y_val, val_preds)), 4),
        }
    else:
        probas = pipeline.predict_proba(X_val)
        confidences = np.max(probas, axis=1)
        pos_probs = probas[:, 1] if probas.shape[1] == 2 else confidences
        baseline_df["prediction"] = val_preds.astype(int)
        baseline_df["confidence"] = np.round(confidences, 4)
        training_metrics = {
            "accuracy": round(float(sk_metrics.accuracy_score(y_val, val_preds)), 4),
            "precision": round(float(sk_metrics.precision_score(y_val, val_preds, zero_division=0)), 4),
            "recall": round(float(sk_metrics.recall_score(y_val, val_preds, zero_division=0)), 4),
            "f1": round(float(sk_metrics.f1_score(y_val, val_preds, zero_division=0)), 4),
            "roc_auc": round(float(sk_metrics.roc_auc_score(y_val, pos_probs)), 4),
        }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifacts_dir / f"{slug}_{version}.joblib"
    joblib.dump(pipeline, artifact_path)
    return artifact_path, training_metrics, baseline_df


def score_dataframe_with_artifact(
    artifact_path: str | Path,
    feature_cols: list[str],
    df: pd.DataFrame,
    model_type: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run real inference with a persisted scikit-learn artifact."""
    pipeline = joblib.load(artifact_path)
    X = df[feature_cols].copy()
    preds = pipeline.predict(X)
    confs = None
    if model_type != "regression" and hasattr(pipeline, "predict_proba"):
        probas = pipeline.predict_proba(X)
        confs = np.max(probas, axis=1)
    return preds, confs
