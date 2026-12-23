"""Integration and end-to-end API workflow tests (including auth, dedup, delayed labels, alerts, SHAP, simulator, SDK)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make SDK importable for SDK integration test
_SDK_PATH = Path(__file__).resolve().parents[2] / "sdk" / "python"
if str(_SDK_PATH) not in sys.path:
    sys.path.insert(0, str(_SDK_PATH))


def test_auth_required_on_protected_endpoints(client):
    r_health = client.get("/health")
    assert r_health.status_code == 200

    r_no_key = client.get("/api/v1/models")
    assert r_no_key.status_code == 401

    r_bad_key = client.get("/api/v1/models", headers={"X-API-Key": "wrong-key"})
    assert r_bad_key.status_code == 403


def test_full_custom_model_end_to_end_workflow(client, auth_headers):
    # 1. Register a prediction-only model (no artifact required)
    reg_payload = {
        "slug": "fraud-detector",
        "name": "Payment Fraud Classifier",
        "description": "Monitors card transaction risk without uploading proprietary weights.",
        "model_type": "binary_classification",
        "framework": "xgboost",
        "version": "1.0.0",
        "feature_schema": {
            "amount": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 10000.0},
            "country": {"dtype": "categorical", "required": True, "allowed_values": ["US", "CA", "UK"]},
        },
    }
    res = client.post("/api/v1/models", json=reg_payload, headers=auth_headers)
    assert res.status_code == 201
    model_id = res.json()["id"]

    # 2. Upload reference baseline CSV
    rng = np.random.default_rng(101)
    base_df = pd.DataFrame(
        {
            "amount": np.round(rng.normal(80.0, 20.0, 200).clip(5.0, 500.0), 2),
            "country": rng.choice(["US", "CA", "UK"], 200, p=[0.6, 0.25, 0.15]),
            "prediction": rng.choice([0, 1], 200, p=[0.85, 0.15]),
            "confidence": np.round(rng.uniform(0.75, 0.96, 200), 3),
        }
    )
    csv_bytes = base_df.to_csv(index=False).encode("utf-8")
    res_b = client.post(
        f"/api/v1/models/{model_id}/baselines",
        files={"file": ("baseline.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"name": "Initial Baseline v1", "notes": "Holdout cohort"},
        headers=auth_headers,
    )
    assert res_b.status_code == 201
    assert res_b.json()["row_count"] == 200
    assert res_b.json()["is_active"] is True

    # 3. Replace baseline explicitly and confirm historical baseline is retained (never silently overwritten)
    res_b2 = client.post(
        f"/api/v1/models/{model_id}/baselines",
        files={"file": ("baseline_v2.csv", io.BytesIO(csv_bytes), "text/csv")},
        data={"name": "Refreshed Baseline v2", "notes": "Explicit replacement"},
        headers=auth_headers,
    )
    assert res_b2.status_code == 201
    baselines = client.get(f"/api/v1/models/{model_id}/baselines", headers=auth_headers).json()
    assert len(baselines) == 2
    assert sum(1 for b in baselines if b["is_active"]) == 1

    # 4. Ingest drifted batch + verify duplicate prediction_id prevention
    events = []
    for i in range(60):
        events.append(
            {
                "model_id": "fraud-detector",
                "model_version": "1.0.0",
                "prediction_id": f"tx-{i:04d}",
                "features": {
                    "amount": float(np.round(rng.normal(240.0, 30.0), 2)),  # Strong drift!
                    "country": "US" if i % 4 != 0 else "BR",  # Unknown category 'BR'
                },
                "prediction": 1 if i % 2 == 0 else 0,
                "confidence": 0.72,
                "latency_ms": 38.5,
            }
        )
    # Include a duplicate prediction_id inside the same batch
    events.append(dict(events[0]))

    res_ing = client.post("/api/v1/predictions/batch", json={"events": events}, headers=auth_headers)
    assert res_ing.status_code == 201
    ing_data = res_ing.json()
    assert ing_data["accepted"] == 60
    assert ing_data["duplicates_skipped"] == 1
    assert ing_data["validation_warnings"] >= 15  # 'BR' unknown category warnings

    # 5. Evaluate BEFORE ground truth -> drift & alerts detected, performance MUST be unavailable
    res_eval1 = client.post(f"/api/v1/models/{model_id}/evaluate", json={}, headers=auth_headers)
    assert res_eval1.status_code == 200
    latest1 = client.get(f"/api/v1/models/{model_id}/monitoring/latest", headers=auth_headers).json()
    assert latest1["performance"]["status"] == "unavailable"
    assert any(fd["feature_name"] == "amount" and fd["status"] == "critical" for fd in latest1["feature_drifts"])

    # Verify alert generated and deduplicated on second run
    incidents_before = client.get(f"/api/v1/incidents?model_id={model_id}", headers=auth_headers).json()
    assert len(incidents_before) >= 1
    initial_inc_count = len(incidents_before)

    client.post(f"/api/v1/models/{model_id}/evaluate", json={}, headers=auth_headers)
    incidents_after = client.get(f"/api/v1/incidents?model_id={model_id}", headers=auth_headers).json()
    assert len(incidents_after) == initial_inc_count  # Deduplicated!
    assert any(i["occurrence_count"] >= 2 for i in incidents_after)

    # Acknowledge & resolve an incident
    inc_id = incidents_after[0]["id"]
    r_ack = client.post(f"/api/v1/incidents/{inc_id}/action", json={"action": "acknowledge"}, headers=auth_headers)
    assert r_ack.status_code == 200 and r_ack.json()["status"] == "acknowledged"
    r_res = client.post(
        f"/api/v1/incidents/{inc_id}/action",
        json={"action": "resolve", "note": "Verified upstream pricing update."},
        headers=auth_headers,
    )
    assert r_res.status_code == 200 and r_res.json()["status"] == "resolved"

    # 6. Submit delayed ground-truth outcomes (including an unmatched ID)
    gt_outcomes = [
        {"model_id": "fraud-detector", "prediction_id": f"tx-{i:04d}", "actual_value": 1 if i % 3 == 0 else 0}
        for i in range(45)
    ]
    gt_outcomes.append({"model_id": "fraud-detector", "prediction_id": "non-existent-id", "actual_value": 0})
    res_gt = client.post("/api/v1/ground-truth/batch", json={"outcomes": gt_outcomes}, headers=auth_headers)
    assert res_gt.status_code == 201
    assert res_gt.json()["matched"] == 45
    assert res_gt.json()["unmatched"] == 1

    # 7. Re-evaluate WITH ground truth -> genuine performance metrics computed
    client.post(f"/api/v1/models/{model_id}/evaluate", json={}, headers=auth_headers)
    latest2 = client.get(f"/api/v1/models/{model_id}/monitoring/latest", headers=auth_headers).json()
    assert latest2["performance"]["status"] != "unavailable"
    assert latest2["performance"]["evaluated_count"] == 45
    assert latest2["performance"]["ground_truth_coverage"] == 0.75
    assert "f1" in latest2["performance"]["metrics"]

    # 8. Explainability without artifact returns honest statistical fallback (never fake SHAP)
    exp = client.get(f"/api/v1/models/{model_id}/explainability/global", headers=auth_headers).json()
    assert exp["mode"] == "statistical_fallback"
    assert exp["artifact_available"] is False


def test_demo_simulator_shap_and_comparison_e2e(client, auth_headers):
    # Reset & bootstrap full deterministic demo environment
    r_reset = client.post("/api/v1/simulator/reset", headers=auth_headers)
    assert r_reset.status_code == 200
    assert set(r_reset.json()["models"]) == {"customer-churn", "loan-default-risk", "energy-consumption"}

    # Overview dashboard returns real backend KPIs
    ov = client.get("/api/v1/dashboard/overview", headers=auth_headers).json()
    assert ov["kpis"]["registered_models"] == 3
    assert ov["kpis"]["total_predictions"] > 600

    # Real SHAP global explanation works for customer-churn (has sklearn artifact)
    exp_global = client.get("/api/v1/models/customer-churn/explainability/global", headers=auth_headers).json()
    assert exp_global["mode"] == "shap"
    assert exp_global["artifact_available"] is True
    assert len(exp_global["global_importance"]) == 6

    # Real local SHAP explanation works for an individual prediction
    preds = client.get("/api/v1/predictions?model_id=customer-churn&page_size=5", headers=auth_headers).json()
    assert preds["total"] > 0
    first_id = preds["items"][0]["id"]
    exp_local = client.get(f"/api/v1/predictions/{first_id}/explain", headers=auth_headers).json()
    assert exp_local["mode"] == "shap"
    assert len(exp_local["contributions"]) == 6

    # Model version comparison works between customer-churn v1.0.0 and v1.1.0
    cmp_res = client.get("/api/v1/models/customer-churn/compare", headers=auth_headers).json()
    assert len(cmp_res["versions"]) == 2
    assert {v["version"] for v in cmp_res["versions"]} == {"1.0.0", "1.1.0"}

    # Incompatible task comparison is rejected cleanly
    bad_cmp = client.get(
        "/api/v1/models/customer-churn/compare?compare_with_model_id=energy-consumption",
        headers=auth_headers,
    )
    assert bad_cmp.status_code == 400

    # Trigger sudden_drift scenario through real pipeline and verify critical status
    sim_res = client.post(
        "/api/v1/simulator/run",
        json={"model_slug": "loan-default-risk", "scenario": "sudden_drift", "count": 90, "seed": 555},
        headers=auth_headers,
    )
    assert sim_res.status_code == 200
    assert sim_res.json()["overall_health"] == "critical"

    # DataDoctor export endpoint returns valid bridge payload
    dd = client.get("/api/v1/models/customer-churn/quality/datadoctor-export", headers=auth_headers).json()
    assert dd["schema_version"] == "datadoctor-bridge/1.0"


def test_python_sdk_against_live_asgi_app(client, auth_headers):
    from modelwatch import ModelWatchClient

    # Connect SDK directly to TestClient's synchronous ASGI transport
    with ModelWatchClient(
        base_url="http://testserver/api/v1",
        api_key="mw-test-key",
        transport=client._transport,
    ) as sdk:
        m = sdk.register_model(
            slug="sdk-test-regressor",
            name="SDK Test Regressor",
            model_type="regression",
            feature_schema={"x": {"dtype": "numerical", "required": True}},
        )
        assert m["slug"] == "sdk-test-regressor"

        with sdk.track_inference() as t:
            _ = 2 + 2
        assert t["latency_ms"] >= 0.0

        res = sdk.log_prediction(
            model_id="sdk-test-regressor",
            features={"x": 42.5},
            prediction=105.2,
            prediction_id="sdk-pred-001",
            latency_ms=t["latency_ms"],
        )
        assert res["accepted"] == 1

        gt = sdk.log_ground_truth("sdk-test-regressor", "sdk-pred-001", actual_value=108.0)
        assert gt["matched"] == 1
