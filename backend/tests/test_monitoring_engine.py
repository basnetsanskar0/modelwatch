"""Unit tests for the decoupled statistical monitoring, quality, performance, and recommendations engines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.monitoring.drift import DriftThresholds, adjust_p_values, evaluate_dataset_drift
from app.monitoring.performance import evaluate_performance
from app.monitoring.prediction_drift import evaluate_prediction_drift
from app.monitoring.profiling import infer_feature_types, profile_baseline_dataframe
from app.monitoring.quality import evaluate_data_quality
from app.monitoring.recommendations import generate_recommendations


def test_stable_distribution_no_false_positive_drift():
    rng = np.random.default_rng(1234)
    base_df = pd.DataFrame(
        {
            "amount": rng.normal(100.0, 15.0, size=600),
            "segment": rng.choice(["A", "B", "C"], size=600, p=[0.5, 0.3, 0.2]),
            "prediction": rng.choice([0, 1], size=600, p=[0.7, 0.3]),
        }
    )
    cur_df = pd.DataFrame(
        {
            "amount": rng.normal(100.4, 15.1, size=400),
            "segment": rng.choice(["A", "B", "C"], size=400, p=[0.49, 0.31, 0.20]),
        }
    )
    ftypes = infer_feature_types(base_df)
    f_profiles, _ = profile_baseline_dataframe(base_df, ftypes, "binary_classification")

    results = evaluate_dataset_drift(base_df, f_profiles, ftypes, cur_df, DriftThresholds())
    assert len(results) == 2
    for r in results:
        assert r["status"] == "healthy", f"Unexpected drift on stable feature {r['feature_name']}: {r}"
        assert r["psi"] < 0.10


def test_known_distribution_shift_detects_critical_drift():
    rng = np.random.default_rng(42)
    base_df = pd.DataFrame(
        {
            "charges": rng.normal(60.0, 12.0, size=500),
            "plan": rng.choice(["basic", "pro", "enterprise"], size=500, p=[0.6, 0.3, 0.1]),
        }
    )
    cur_df = pd.DataFrame(
        {
            "charges": rng.normal(115.0, 14.0, size=250),  # Major mean shift (+4.5 std)
            "plan": rng.choice(["basic", "pro", "enterprise"], size=250, p=[0.15, 0.25, 0.60]),
        }
    )
    ftypes = {"charges": "numerical", "plan": "categorical"}
    f_profiles, _ = profile_baseline_dataframe(base_df, ftypes, "binary_classification")

    results = evaluate_dataset_drift(base_df, f_profiles, ftypes, cur_df, DriftThresholds())
    by_feat = {r["feature_name"]: r for r in results}

    assert by_feat["charges"]["status"] == "critical"
    assert by_feat["charges"]["psi"] > 0.25
    assert by_feat["charges"]["adjusted_p_value"] < 0.001
    assert by_feat["charges"]["practically_significant"] is True

    assert by_feat["plan"]["status"] == "critical"
    assert by_feat["plan"]["psi"] > 0.25
    assert by_feat["plan"]["method"] == "psi_js_chi2"


def test_insufficient_sample_size_returns_insufficient_data():
    rng = np.random.default_rng(7)
    base_df = pd.DataFrame({"x": rng.normal(0, 1, size=200)})
    cur_df = pd.DataFrame({"x": rng.normal(5, 1, size=12)})  # Below min_sample_size=30
    ftypes = {"x": "numerical"}
    f_profiles, _ = profile_baseline_dataframe(base_df, ftypes, "regression")

    results = evaluate_dataset_drift(base_df, f_profiles, ftypes, cur_df, DriftThresholds(min_sample_size=30))
    assert results[0]["status"] == "insufficient_data"
    assert results[0]["psi"] is None


def test_multiple_testing_fdr_adjustment():
    raw = [0.001, 0.02, 0.04, 0.50, None]
    adj = adjust_p_values(raw, method="fdr_bh")
    assert adj[0] == pytest.approx(0.004)
    assert adj[1] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.053333, rel=1e-3)
    assert adj[3] == pytest.approx(0.50)
    assert adj[4] is None


def test_missing_values_type_range_and_unknown_categories_detected():
    schema = {
        "age": {"dtype": "numerical", "required": True, "min_value": 18, "max_value": 95},
        "tier": {"dtype": "categorical", "required": True, "allowed_values": ["free", "paid"]},
    }
    events = [
        {"age": 30, "tier": "free"},
        {"age": None, "tier": "paid"},
        {"age": None, "tier": "enterprise_new"},
        {"age": "not-a-number", "tier": "free"},
        {"age": float("inf"), "tier": "paid"},
        {"age": 250, "tier": "free", "extra_col": 1},
    ]
    findings = evaluate_data_quality(
        events_features=events,
        feature_schema=schema,
        baseline_profiles={},
        missing_warning=0.05,
        missing_critical=0.20,
        duplicate_attempts=3,
    )
    types_found = {f["check_type"] for f in findings}
    assert "missing_values" in types_found
    assert "type_mismatch" in types_found
    assert "infinite_value" in types_found
    assert "range_violation" in types_found
    assert "unknown_category" in types_found
    assert "schema_extra_field" in types_found
    assert "duplicate_events" in types_found


def test_classification_and_regression_performance_and_unavailable_ground_truth():
    # Unavailable when no ground truth
    unavail = evaluate_performance("binary_classification", total_predictions=100, y_true_raw=[], y_pred_raw=[])
    assert unavail["status"] == "unavailable"
    assert unavail["ground_truth_coverage"] == 0.0
    assert unavail["metrics"] == {}

    # Binary classification with real ground truth
    y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0]
    y_pred = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0]
    confs = [0.9, 0.85, 0.8, 0.78, 0.6, 0.88, 0.91, 0.84, 0.75, 0.62, 0.89, 0.92]
    cls_res = evaluate_performance(
        "binary_classification",
        total_predictions=24,
        y_true_raw=y_true,
        y_pred_raw=y_pred,
        confidences_raw=confs,
    )
    assert cls_res["status"] == "healthy"
    assert cls_res["ground_truth_coverage"] == pytest.approx(0.5)
    assert cls_res["metrics"]["accuracy"] == pytest.approx(10 / 12, rel=1e-3)
    assert cls_res["metrics"]["roc_auc"] is not None
    assert "accuracy_95" in cls_res["confidence_intervals"]

    # Regression metrics
    yt_reg = [100.0, 120.0, 140.0, 160.0, 180.0, 200.0, 220.0, 240.0, 260.0, 280.0]
    yp_reg = [102.0, 118.0, 143.0, 158.0, 181.0, 198.0, 222.0, 239.0, 263.0, 278.0]
    reg_res = evaluate_performance(
        "regression",
        total_predictions=10,
        y_true_raw=yt_reg,
        y_pred_raw=yp_reg,
        primary_metric="r2",
        warning_threshold=0.80,
        critical_threshold=0.60,
    )
    assert reg_res["status"] == "healthy"
    assert reg_res["metrics"]["r2"] > 0.99
    assert reg_res["metrics"]["mae"] < 3.0


def test_prediction_drift_and_responsible_recommendations():
    rng = np.random.default_rng(99)
    base_df = pd.DataFrame(
        {
            "f1": rng.normal(0, 1, 200),
            "prediction": rng.choice([0, 1], 200, p=[0.8, 0.2]),
            "confidence": rng.uniform(0.75, 0.95, 200),
        }
    )
    _, pred_prof = profile_baseline_dataframe(base_df, {"f1": "numerical"}, "binary_classification")

    cur_preds = pd.Series(rng.choice([0, 1], 120, p=[0.3, 0.7]))
    cur_confs = pd.Series(rng.uniform(0.51, 0.65, 120))
    pd_res = evaluate_prediction_drift(
        "binary_classification", pred_prof, base_df, cur_preds, cur_confs, DriftThresholds()
    )
    assert pd_res["status"] in ("warning", "critical")
    assert "does NOT" in pd_res["explanation"]

    # Single drift without ground truth should recommend collecting ground truth, NOT automatic retraining
    recs = generate_recommendations(
        feature_drift_results=[{"feature_name": "f1", "psi": 0.31, "status": "critical"}],
        prediction_drift=pd_res,
        performance={"status": "unavailable", "evaluated_count": 0, "ground_truth_coverage": 0.0, "metrics": {}},
        quality_findings=[],
        operational={"latency_status": "healthy"},
    )
    rec_ids = [r["id"] for r in recs]
    assert "collect-ground-truth" in rec_ids
    assert "consider-retraining" not in rec_ids
