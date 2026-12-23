"""Pydantic v2 request and response schemas for ModelWatch API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ModelTaskType = Literal[
    "binary_classification",
    "multiclass_classification",
    "regression",
]
HealthStatus = Literal["healthy", "warning", "critical", "insufficient_data", "unknown"]
SeverityLevel = Literal["info", "warning", "critical"]
IncidentStatus = Literal["open", "acknowledged", "resolved"]


class FeatureSchemaEntry(BaseModel):
    name: str
    dtype: Literal["numerical", "categorical"] = "numerical"
    required: bool = True
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: list[str] | None = None
    description: str = ""


class MonitoringConfigSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    drift_window_hours: int = Field(default=168, ge=1, le=24 * 365)
    min_sample_size: int = Field(default=30, ge=10, le=10000)
    psi_warning_threshold: float = Field(default=0.10, gt=0.0, lt=5.0)
    psi_critical_threshold: float = Field(default=0.25, gt=0.0, lt=5.0)
    ks_alpha: float = Field(default=0.05, gt=0.0001, lt=0.5)
    js_warning_threshold: float = Field(default=0.10, gt=0.0, lt=1.0)
    js_critical_threshold: float = Field(default=0.20, gt=0.0, lt=1.0)
    perf_primary_metric: str = "f1"
    perf_warning_threshold: float = 0.78
    perf_critical_threshold: float = 0.70
    latency_p95_warning_ms: float = Field(default=120.0, gt=0.0)
    latency_p95_critical_ms: float = Field(default=250.0, gt=0.0)
    missing_rate_warning: float = Field(default=0.05, ge=0.0, le=1.0)
    missing_rate_critical: float = Field(default=0.15, ge=0.0, le=1.0)
    alert_cooldown_minutes: int = Field(default=30, ge=0, le=10080)
    multiple_testing_correction: Literal["fdr_bh", "bonferroni", "none"] = "fdr_bh"
    webhook_url: str | None = None


class ModelCreateRequest(BaseModel):
    slug: str = Field(..., min_length=2, max_length=128, pattern=r"^[a-z0-9][a-z0-9\-_]*$")
    name: str = Field(..., min_length=2, max_length=200)
    description: str = ""
    model_type: ModelTaskType
    prediction_task: str = "classification"
    framework: str = "scikit-learn"
    owner: str = "ml-platform"
    tags: list[str] = Field(default_factory=list)
    version: str = Field(default="1.0.0", min_length=1, max_length=64)
    deployed_at: datetime | None = None
    feature_schema: dict[str, dict[str, Any]] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    monitoring_config: MonitoringConfigSchema | None = None


class ModelVersionCreateRequest(BaseModel):
    version: str = Field(..., min_length=1, max_length=64)
    status: Literal["active", "staging", "archived"] = "active"
    deployed_at: datetime | None = None
    feature_schema: dict[str, dict[str, Any]] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    mlflow_run_id: str | None = None
    training_metrics: dict[str, Any] = Field(default_factory=dict)
    set_active: bool = True


class ModelVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    model_id: str
    version: str
    status: str
    deployed_at: datetime
    feature_schema: dict[str, Any]
    output_schema: dict[str, Any]
    mlflow_run_id: str | None
    mlflow_experiment_name: str | None
    artifact_path: str | None
    training_metrics: dict[str, Any]
    is_active: bool
    created_at: datetime


class ModelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    slug: str
    name: str
    description: str
    model_type: str
    prediction_task: str
    framework: str
    owner: str
    tags: list[str]
    is_demo: bool
    current_health: str
    created_at: datetime
    updated_at: datetime
    active_version: str | None = None
    versions: list[ModelVersionOut] = Field(default_factory=list)
    monitoring_config: MonitoringConfigSchema | None = None
    prediction_count: int = 0
    open_incident_count: int = 0
    last_evaluation_at: datetime | None = None
    last_prediction_at: datetime | None = None


class BaselineOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    model_id: str
    model_version_id: str
    name: str
    source_format: str
    row_count: int
    feature_types: dict[str, str]
    feature_profiles: dict[str, Any]
    prediction_profile: dict[str, Any]
    is_active: bool
    notes: str
    created_at: datetime
    superseded_at: datetime | None


class BaselineTypeOverrideRequest(BaseModel):
    feature_types: dict[str, Literal["numerical", "categorical"]]


class PredictionEventIn(BaseModel):
    model_id: str = Field(..., description="Model slug or UUID")
    model_version: str | None = None
    prediction_id: str = Field(..., min_length=1, max_length=128)
    timestamp: datetime | None = None
    features: dict[str, Any]
    prediction: float | int | str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    is_simulated: bool = False
    scenario_tag: str | None = None

    @field_validator("features")
    @classmethod
    def validate_features_not_empty(cls, v: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(v, dict):
            raise ValueError("features must be a JSON object")
        return v


class PredictionBatchIn(BaseModel):
    events: list[PredictionEventIn] = Field(..., min_length=1, max_length=5000)


class PredictionIngestionResult(BaseModel):
    accepted: int
    duplicates_skipped: int
    validation_warnings: int
    failed: int
    prediction_ids: list[str] = Field(default_factory=list)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class GroundTruthIn(BaseModel):
    model_id: str
    prediction_id: str
    actual_value: float | int | str
    label_timestamp: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GroundTruthBatchIn(BaseModel):
    outcomes: list[GroundTruthIn] = Field(..., min_length=1, max_length=5000)


class GroundTruthIngestionResult(BaseModel):
    matched: int
    unmatched: int
    duplicates_skipped: int
    errors: list[dict[str, Any]] = Field(default_factory=list)


class PredictionEventOut(BaseModel):
    id: str
    model_id: str
    model_slug: str | None = None
    model_version: str | None = None
    prediction_id: str
    timestamp: datetime
    features: dict[str, Any]
    prediction: float | None
    prediction_label: str | None
    confidence: float | None
    latency_ms: float | None
    ingestion_ms: float | None
    is_simulated: bool
    scenario_tag: str | None
    has_schema_error: bool
    validation_errors: list[str]
    actual_value: float | None = None
    actual_label: str | None = None
    label_timestamp: datetime | None = None


class AlertRuleCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=200)
    rule_type: Literal[
        "feature_drift",
        "prediction_drift",
        "performance",
        "latency",
        "data_quality",
        "volume",
    ]
    metric_name: str
    operator: Literal["gte", "lte", "gt", "lt"] = "gte"
    threshold: float
    severity: SeverityLevel = "warning"
    cooldown_minutes: int = Field(default=30, ge=0, le=10080)
    enabled: bool = True
    webhook_url: str | None = None


class AlertRuleOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    model_id: str
    name: str
    rule_type: str
    metric_name: str
    operator: str
    threshold: float
    severity: str
    cooldown_minutes: int
    enabled: bool
    webhook_url: str | None
    created_at: datetime


class IncidentActionRequest(BaseModel):
    action: Literal["acknowledge", "resolve", "reopen"]
    note: str | None = None


class IncidentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    model_id: str
    model_slug: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    alert_rule_id: str | None
    evaluation_run_id: str | None
    fingerprint: str
    title: str
    severity: str
    status: str
    condition_summary: str
    observed_value: float | None
    threshold_value: float | None
    window_start: datetime | None
    window_end: datetime | None
    evidence_json: dict[str, Any]
    investigation_steps: list[str]
    occurrence_count: int
    acknowledged_at: datetime | None
    resolved_at: datetime | None
    resolution_note: str | None
    created_at: datetime
    updated_at: datetime


class EvaluationTriggerRequest(BaseModel):
    model_version: str | None = None
    window_hours: int | None = Field(default=None, ge=1, le=24 * 365)
    run_async: bool = False


class SimulatorScenarioRequest(BaseModel):
    model_slug: str = "customer-churn"
    scenario: Literal[
        "healthy",
        "gradual_drift",
        "sudden_drift",
        "prediction_drift",
        "performance_degradation",
        "schema_errors",
        "latency_spike",
    ]
    count: int = Field(default=120, ge=20, le=1000)
    include_ground_truth: bool = True
    run_evaluation: bool = True
    seed: int | None = None
