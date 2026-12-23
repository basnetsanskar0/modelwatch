"""Deterministic synthetic data generators for ModelWatch demo models.

Provenance: 100% synthetic datasets generated via reproducible NumPy seeds for
ML observability demonstration. Loan Default Risk uses synthetic features purely
to illustrate drift & performance monitoring and makes no real lending decisions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def generate_customer_churn_data(
    n: int,
    seed: int = 42,
    scenario: str = "healthy",
) -> pd.DataFrame:
    """Generate synthetic telecom/SaaS customer churn features + true outcome."""
    rng = np.random.default_rng(seed)

    monthly_charges = rng.normal(72.0, 22.0, size=n).clip(15.0, 180.0)
    tenure_months = rng.gamma(shape=2.6, scale=10.5, size=n).clip(1.0, 72.0)
    support_tickets_30d = rng.poisson(lam=1.4, size=n).clip(0, 15)
    usage_hours_week = rng.normal(18.0, 6.5, size=n).clip(0.5, 50.0)
    contract_type = rng.choice(["monthly", "one_year", "two_year"], size=n, p=[0.48, 0.30, 0.22])
    payment_method = rng.choice(["credit_card", "bank_transfer", "digital_wallet"], size=n, p=[0.45, 0.32, 0.23])

    if scenario == "gradual_drift":
        monthly_charges = (monthly_charges + rng.normal(18.0, 6.0, size=n)).clip(15.0, 220.0)
        tenure_months = (tenure_months * 0.78).clip(1.0, 72.0)
        contract_type = rng.choice(["monthly", "one_year", "two_year"], size=n, p=[0.68, 0.20, 0.12])
    elif scenario == "sudden_drift":
        monthly_charges = rng.normal(128.0, 24.0, size=n).clip(30.0, 260.0)
        support_tickets_30d = rng.poisson(lam=4.8, size=n).clip(0, 20)
        usage_hours_week = rng.normal(9.5, 4.5, size=n).clip(0.5, 40.0)
        contract_type = rng.choice(["monthly", "one_year", "two_year"], size=n, p=[0.84, 0.11, 0.05])
    elif scenario == "prediction_drift":
        monthly_charges = rng.normal(115.0, 18.0, size=n).clip(20.0, 220.0)
        support_tickets_30d = rng.poisson(lam=4.2, size=n).clip(0, 18)
        contract_type = rng.choice(["monthly", "one_year", "two_year"], size=n, p=[0.82, 0.12, 0.06])
    elif scenario == "schema_errors":
        # Inject unknown categories & extreme ranges into a subset
        contract_type = rng.choice(["monthly", "one_year", "two_year", "enterprise_beta", "trial_v2"], size=n, p=[0.42, 0.22, 0.14, 0.12, 0.10])

    # True underlying churn log-odds
    contract_bonus = np.where(contract_type == "monthly", 0.95, np.where(contract_type == "one_year", -0.35, -1.05))
    logit = (
        -1.35
        + 0.028 * (monthly_charges - 70.0)
        - 0.055 * (tenure_months - 24.0)
        + 0.42 * (support_tickets_30d - 1.5)
        - 0.09 * (usage_hours_week - 18.0)
        + contract_bonus
        + rng.normal(0.0, 0.35, size=n)
    )

    if scenario == "performance_degradation":
        # Concept drift: relationship reverses/degrades due to sudden unmodeled competitor promotion
        logit = (
            0.35
            - 0.025 * (monthly_charges - 70.0)
            + 0.045 * (tenure_months - 24.0)
            - 0.30 * (support_tickets_30d - 1.5)
            + rng.normal(0.0, 0.75, size=n)
        )

    probs = _sigmoid(logit)
    target = (rng.random(n) < probs).astype(int)

    return pd.DataFrame(
        {
            "monthly_charges": np.round(monthly_charges, 2),
            "tenure_months": np.round(tenure_months, 1),
            "support_tickets_30d": support_tickets_30d.astype(int),
            "usage_hours_week": np.round(usage_hours_week, 2),
            "contract_type": contract_type,
            "payment_method": payment_method,
            "target": target,
        }
    )


def generate_loan_default_data(
    n: int,
    seed: int = 104,
    scenario: str = "healthy",
) -> pd.DataFrame:
    """Generate synthetic credit-risk demonstration dataset (synthetic only, no real lending decisions)."""
    rng = np.random.default_rng(seed)

    annual_income = rng.lognormal(mean=11.15, sigma=0.42, size=n).clip(22000.0, 320000.0)
    debt_to_income = rng.beta(a=2.5, b=5.5, size=n).clip(0.02, 0.85)
    credit_utilization = rng.beta(a=2.2, b=3.8, size=n).clip(0.01, 0.99)
    credit_history_years = rng.gamma(shape=3.2, scale=3.1, size=n).clip(0.5, 35.0)
    loan_amount = rng.normal(18500.0, 8200.0, size=n).clip(2000.0, 65000.0)
    employment_status = rng.choice(
        ["full_time", "self_employed", "part_time", "contract"], size=n, p=[0.66, 0.16, 0.10, 0.08]
    )
    home_ownership = rng.choice(["mortgage", "rent", "own"], size=n, p=[0.48, 0.37, 0.15])

    if scenario == "gradual_drift":
        debt_to_income = (debt_to_income + rng.normal(0.11, 0.04, size=n)).clip(0.02, 0.95)
        credit_utilization = (credit_utilization + rng.normal(0.14, 0.05, size=n)).clip(0.02, 0.99)
    elif scenario == "sudden_drift":
        annual_income = rng.lognormal(mean=10.65, sigma=0.48, size=n).clip(18000.0, 260000.0)
        debt_to_income = rng.beta(a=5.2, b=3.5, size=n).clip(0.05, 0.95)
        credit_utilization = rng.beta(a=5.0, b=2.2, size=n).clip(0.10, 0.99)
        employment_status = rng.choice(
            ["full_time", "self_employed", "part_time", "contract"], size=n, p=[0.38, 0.25, 0.20, 0.17]
        )
    elif scenario == "prediction_drift":
        debt_to_income = rng.beta(a=4.8, b=3.8, size=n).clip(0.05, 0.95)
        loan_amount = rng.normal(31000.0, 9500.0, size=n).clip(5000.0, 75000.0)
    elif scenario == "schema_errors":
        employment_status = rng.choice(
            ["full_time", "self_employed", "part_time", "gig_platform", "unverified"], size=n, p=[0.55, 0.14, 0.10, 0.12, 0.09]
        )

    emp_risk = np.where(employment_status == "full_time", -0.55, np.where(employment_status == "self_employed", 0.15, 0.55))
    home_risk = np.where(home_ownership == "own", -0.45, np.where(home_ownership == "mortgage", -0.10, 0.35))

    logit = (
        -0.55
        - 0.000024 * (annual_income - 72000.0)
        + 6.2 * (debt_to_income - 0.32)
        + 4.5 * (credit_utilization - 0.38)
        - 0.11 * (credit_history_years - 9.0)
        + 0.00006 * (loan_amount - 18000.0)
        + emp_risk
        + home_risk
        + rng.normal(0.0, 0.28, size=n)
    )

    if scenario == "performance_degradation":
        logit = -0.3 + rng.normal(0.0, 1.3, size=n) - 2.0 * (debt_to_income - 0.35)

    probs = _sigmoid(logit)
    target = (rng.random(n) < probs).astype(int)

    return pd.DataFrame(
        {
            "annual_income": np.round(annual_income, 2),
            "debt_to_income": np.round(debt_to_income, 4),
            "credit_utilization": np.round(credit_utilization, 4),
            "credit_history_years": np.round(credit_history_years, 1),
            "loan_amount": np.round(loan_amount, 2),
            "employment_status": employment_status,
            "home_ownership": home_ownership,
            "target": target,
        }
    )


def generate_energy_consumption_data(
    n: int,
    seed: int = 207,
    scenario: str = "healthy",
) -> pd.DataFrame:
    """Generate synthetic smart-grid building energy consumption (kWh) regression data."""
    rng = np.random.default_rng(seed)

    temperature_c = rng.normal(19.0, 6.0, size=n).clip(-10.0, 44.0)
    humidity_pct = rng.normal(52.0, 14.0, size=n).clip(15.0, 98.0)
    wind_speed_kmh = rng.gamma(shape=2.4, scale=5.5, size=n).clip(0.0, 65.0)
    occupancy_ratio = rng.beta(a=2.8, b=2.4, size=n).clip(0.05, 1.0)
    hour_of_day = rng.integers(0, 24, size=n)
    building_zone = rng.choice(["commercial", "residential", "industrial"], size=n, p=[0.44, 0.36, 0.20])
    day_type = rng.choice(["weekday", "weekend"], size=n, p=[0.71, 0.29])

    if scenario == "gradual_drift":
        # Heatwave / seasonal shift
        temperature_c = rng.normal(28.5, 5.5, size=n).clip(5.0, 46.0)
        humidity_pct = rng.normal(69.0, 12.0, size=n).clip(25.0, 99.0)
    elif scenario == "sudden_drift":
        temperature_c = rng.normal(35.5, 4.2, size=n).clip(18.0, 48.0)
        humidity_pct = rng.normal(79.0, 9.0, size=n).clip(40.0, 99.0)
        occupancy_ratio = rng.beta(a=5.0, b=1.6, size=n).clip(0.15, 1.0)
    elif scenario == "prediction_drift":
        temperature_c = rng.normal(33.0, 4.5, size=n).clip(15.0, 46.0)
        building_zone = rng.choice(["commercial", "residential", "industrial"], size=n, p=[0.25, 0.20, 0.55])
    elif scenario == "schema_errors":
        building_zone = rng.choice(["commercial", "residential", "industrial", "datacenter_new"], size=n, p=[0.38, 0.30, 0.16, 0.16])

    zone_base = np.where(building_zone == "industrial", 145.0, np.where(building_zone == "commercial", 95.0, 52.0))
    day_adj = np.where(day_type == "weekday", 18.0, -10.0)
    hvac_load = 3.1 * np.abs(temperature_c - 20.0) + 0.55 * humidity_pct
    diurnal = 22.0 * np.sin((hour_of_day - 7.0) * np.pi / 12.0)

    target = (
        zone_base
        + day_adj
        + hvac_load
        + 68.0 * occupancy_ratio
        + diurnal
        - 0.35 * wind_speed_kmh
        + rng.normal(0.0, 8.5, size=n)
    )

    if scenario == "performance_degradation":
        # Unmodeled nonlinear HVAC compressor surge + equipment fault noise
        target = target + 48.0 * np.maximum(0.0, (temperature_c - 24.0) / 8.0) + rng.normal(32.0, 28.0, size=n)

    target = np.clip(target, 15.0, 500.0)

    return pd.DataFrame(
        {
            "temperature_c": np.round(temperature_c, 2),
            "humidity_pct": np.round(humidity_pct, 1),
            "wind_speed_kmh": np.round(wind_speed_kmh, 1),
            "occupancy_ratio": np.round(occupancy_ratio, 3),
            "hour_of_day": hour_of_day.astype(int),
            "building_zone": building_zone,
            "day_type": day_type,
            "target": np.round(target, 2),
        }
    )


DEMO_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "customer-churn": {
        "name": "Customer Churn Classifier",
        "description": (
            "Predicts 30-day subscription churn probability from billing, tenure, usage, and support activity. "
            "Trained on reproducible synthetic telecom/SaaS cohort data."
        ),
        "model_type": "binary_classification",
        "prediction_task": "Customer Retention / Churn Risk",
        "framework": "scikit-learn",
        "owner": "growth-ml-team",
        "tags": ["demo", "classification", "retention", "shap-enabled"],
        "generator": generate_customer_churn_data,
        "feature_schema": {
            "monthly_charges": {"dtype": "numerical", "required": True, "min_value": 5.0, "max_value": 240.0},
            "tenure_months": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 120.0},
            "support_tickets_30d": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 30.0},
            "usage_hours_week": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 100.0},
            "contract_type": {"dtype": "categorical", "required": True, "allowed_values": ["monthly", "one_year", "two_year"]},
            "payment_method": {"dtype": "categorical", "required": True, "allowed_values": ["credit_card", "bank_transfer", "digital_wallet"]},
        },
        "output_schema": {"type": "binary_class", "classes": ["0", "1"], "positive_label": "1"},
        "base_latency_ms": 28.0,
    },
    "loan-default-risk": {
        "name": "Loan Default Risk Classifier",
        "description": (
            "Synthetic demonstration model estimating probability of credit default to showcase drift, "
            "calibration, and performance monitoring. Uses synthetic data only — never real lending decisions."
        ),
        "model_type": "binary_classification",
        "prediction_task": "Credit Risk Scoring (Synthetic Demo)",
        "framework": "scikit-learn",
        "owner": "risk-analytics",
        "tags": ["demo", "classification", "synthetic-risk", "shap-enabled"],
        "generator": generate_loan_default_data,
        "feature_schema": {
            "annual_income": {"dtype": "numerical", "required": True, "min_value": 10000.0, "max_value": 500000.0},
            "debt_to_income": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 1.0},
            "credit_utilization": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 1.0},
            "credit_history_years": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 60.0},
            "loan_amount": {"dtype": "numerical", "required": True, "min_value": 500.0, "max_value": 100000.0},
            "employment_status": {"dtype": "categorical", "required": True, "allowed_values": ["full_time", "self_employed", "part_time", "contract"]},
            "home_ownership": {"dtype": "categorical", "required": True, "allowed_values": ["mortgage", "rent", "own"]},
        },
        "output_schema": {"type": "binary_class", "classes": ["0", "1"], "positive_label": "1"},
        "base_latency_ms": 34.0,
    },
    "energy-consumption": {
        "name": "Energy Consumption Regressor",
        "description": (
            "Forecasts hourly building electricity demand (kWh) from weather telemetry, occupancy, and zone profile. "
            "Demonstrates continuous target drift, residual analysis, and regression degradation."
        ),
        "model_type": "regression",
        "prediction_task": "Hourly Load Forecasting (kWh)",
        "framework": "scikit-learn",
        "owner": "grid-forecasting",
        "tags": ["demo", "regression", "weather", "shap-enabled"],
        "generator": generate_energy_consumption_data,
        "feature_schema": {
            "temperature_c": {"dtype": "numerical", "required": True, "min_value": -30.0, "max_value": 55.0},
            "humidity_pct": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 100.0},
            "wind_speed_kmh": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 150.0},
            "occupancy_ratio": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 1.0},
            "hour_of_day": {"dtype": "numerical", "required": True, "min_value": 0.0, "max_value": 23.0},
            "building_zone": {"dtype": "categorical", "required": True, "allowed_values": ["commercial", "residential", "industrial"]},
            "day_type": {"dtype": "categorical", "required": True, "allowed_values": ["weekday", "weekend"]},
        },
        "output_schema": {"type": "continuous", "unit": "kWh"},
        "base_latency_ms": 22.0,
    },
}
