"""SQLAlchemy ORM entities for ModelWatch (14 core tables)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class MLModel(Base):
    __tablename__ = "models"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    slug: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    model_type: Mapped[str] = mapped_column(String(64), nullable=False)  # binary_classification | multiclass_classification | regression
    prediction_task: Mapped[str] = mapped_column(String(128), default="classification", nullable=False)
    framework: Mapped[str] = mapped_column(String(64), default="scikit-learn", nullable=False)
    owner: Mapped[str] = mapped_column(String(128), default="ml-platform", nullable=False)
    tags: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    current_health: Mapped[str] = mapped_column(String(32), default="unknown", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    versions: Mapped[list[ModelVersion]] = relationship(back_populates="model", cascade="all, delete-orphan")
    monitoring_config: Mapped[MonitoringConfig | None] = relationship(back_populates="model", uselist=False, cascade="all, delete-orphan")
    alert_rules: Mapped[list[AlertRule]] = relationship(back_populates="model", cascade="all, delete-orphan")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_id", "version", name="uq_model_version"),
        Index("ix_model_versions_model_active", "model_id", "is_active"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)  # active | staging | archived
    deployed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    feature_schema: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    output_schema: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    mlflow_experiment_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    training_metrics: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    model: Mapped[MLModel] = relationship(back_populates="versions")
    reference_datasets: Mapped[list[ReferenceDataset]] = relationship(back_populates="model_version", cascade="all, delete-orphan")


class ReferenceDataset(Base):
    __tablename__ = "reference_datasets"
    __table_args__ = (
        Index("ix_reference_datasets_version_active", "model_version_id", "is_active"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    model_version_id: Mapped[str] = mapped_column(String(36), ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    source_format: Mapped[str] = mapped_column(String(32), nullable=False)  # csv | parquet | json
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    feature_types: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    feature_profiles: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    prediction_profile: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    model_version: Mapped[ModelVersion] = relationship(back_populates="reference_datasets")


class PredictionEvent(Base):
    __tablename__ = "prediction_events"
    __table_args__ = (
        UniqueConstraint("model_id", "prediction_id", name="uq_model_prediction_id"),
        Index("ix_prediction_events_model_ts", "model_id", "timestamp"),
        Index("ix_prediction_events_version_ts", "model_version_id", "timestamp"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    model_version_id: Mapped[str] = mapped_column(String(36), ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    prediction_id: Mapped[str] = mapped_column(String(128), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    prediction: Mapped[float | None] = mapped_column(Float, nullable=True)
    prediction_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    ingestion_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    scenario_tag: Mapped[str | None] = mapped_column(String(64), nullable=True)
    has_schema_error: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    validation_errors: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    ground_truth: Mapped[GroundTruthOutcome | None] = relationship(back_populates="prediction_event", uselist=False, cascade="all, delete-orphan")


class GroundTruthOutcome(Base):
    __tablename__ = "ground_truth_outcomes"
    __table_args__ = (
        UniqueConstraint("prediction_event_id", name="uq_ground_truth_event"),
        Index("ix_ground_truth_model_ts", "model_id", "label_timestamp"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    prediction_event_id: Mapped[str] = mapped_column(String(36), ForeignKey("prediction_events.id", ondelete="CASCADE"), nullable=False)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    prediction_id: Mapped[str] = mapped_column(String(128), nullable=False)
    actual_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    actual_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    label_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    prediction_event: Mapped[PredictionEvent] = relationship(back_populates="ground_truth")


class MonitoringConfig(Base):
    __tablename__ = "monitoring_configs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), unique=True, nullable=False)
    drift_window_hours: Mapped[int] = mapped_column(Integer, default=168, nullable=False)
    min_sample_size: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    psi_warning_threshold: Mapped[float] = mapped_column(Float, default=0.10, nullable=False)
    psi_critical_threshold: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    ks_alpha: Mapped[float] = mapped_column(Float, default=0.05, nullable=False)
    js_warning_threshold: Mapped[float] = mapped_column(Float, default=0.10, nullable=False)
    js_critical_threshold: Mapped[float] = mapped_column(Float, default=0.20, nullable=False)
    perf_primary_metric: Mapped[str] = mapped_column(String(64), default="f1", nullable=False)
    perf_warning_threshold: Mapped[float] = mapped_column(Float, default=0.78, nullable=False)
    perf_critical_threshold: Mapped[float] = mapped_column(Float, default=0.70, nullable=False)
    latency_p95_warning_ms: Mapped[float] = mapped_column(Float, default=120.0, nullable=False)
    latency_p95_critical_ms: Mapped[float] = mapped_column(Float, default=250.0, nullable=False)
    missing_rate_warning: Mapped[float] = mapped_column(Float, default=0.05, nullable=False)
    missing_rate_critical: Mapped[float] = mapped_column(Float, default=0.15, nullable=False)
    alert_cooldown_minutes: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    multiple_testing_correction: Mapped[str] = mapped_column(String(32), default="fdr_bh", nullable=False)
    webhook_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    model: Mapped[MLModel] = relationship(back_populates="monitoring_config")


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index("ix_eval_runs_model_completed", "model_id", "completed_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    model_version_id: Mapped[str] = mapped_column(String(36), ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    reference_dataset_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("reference_datasets.id", ondelete="SET NULL"), nullable=True)
    trigger_type: Mapped[str] = mapped_column(String(32), default="manual", nullable=False)  # manual | scheduled | simulator | api
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sample_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    labeled_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="running", nullable=False)  # running | completed | failed
    overall_health: Mapped[str] = mapped_column(String(32), default="unknown", nullable=False)  # healthy | warning | critical | insufficient_data
    summary_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    recommendations_json: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    operational_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class PerformanceMetric(Base):
    __tablename__ = "performance_metrics"
    __table_args__ = (
        Index("ix_perf_metrics_model_computed", "model_id", "computed_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    evaluation_run_id: Mapped[str] = mapped_column(String(36), ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    model_version_id: Mapped[str] = mapped_column(String(36), ForeignKey("model_versions.id", ondelete="CASCADE"), nullable=False)
    task_type: Mapped[str] = mapped_column(String(64), nullable=False)
    evaluated_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_predictions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    ground_truth_coverage: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="unavailable", nullable=False)  # healthy | warning | critical | unavailable
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    confidence_intervals_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class FeatureDriftResult(Base):
    __tablename__ = "feature_drift_results"
    __table_args__ = (
        Index("ix_feature_drift_model_feature", "model_id", "feature_name", "computed_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    evaluation_run_id: Mapped[str] = mapped_column(String(36), ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    feature_name: Mapped[str] = mapped_column(String(128), nullable=False)
    feature_type: Mapped[str] = mapped_column(String(32), nullable=False)  # numerical | categorical
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    statistic: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    adjusted_p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    psi: Mapped[float | None] = mapped_column(Float, nullable=True)
    js_divergence: Mapped[float | None] = mapped_column(Float, nullable=True)
    wasserstein: Mapped[float | None] = mapped_column(Float, nullable=True)
    threshold: Mapped[float] = mapped_column(Float, default=0.10, nullable=False)
    sample_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    baseline_sample_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    statistically_significant: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    practically_significant: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="healthy", nullable=False)
    baseline_dist: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    current_dist: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, default="", nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class PredictionDriftResult(Base):
    __tablename__ = "prediction_drift_results"
    __table_args__ = (
        Index("ix_pred_drift_model_computed", "model_id", "computed_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    evaluation_run_id: Mapped[str] = mapped_column(String(36), ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    statistic: Mapped[float | None] = mapped_column(Float, nullable=True)
    p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    psi: Mapped[float | None] = mapped_column(Float, nullable=True)
    js_divergence: Mapped[float | None] = mapped_column(Float, nullable=True)
    positive_rate_baseline: Mapped[float | None] = mapped_column(Float, nullable=True)
    positive_rate_current: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_confidence_baseline: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_confidence_current: Mapped[float | None] = mapped_column(Float, nullable=True)
    low_confidence_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    baseline_dist: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    current_dist: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    confidence_dist: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="healthy", nullable=False)
    explanation: Mapped[str] = mapped_column(Text, default="", nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class DataQualityFinding(Base):
    __tablename__ = "data_quality_findings"
    __table_args__ = (
        Index("ix_dq_findings_model_computed", "model_id", "computed_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    evaluation_run_id: Mapped[str] = mapped_column(String(36), ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    check_type: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    severity: Mapped[str] = mapped_column(String(32), default="warning", nullable=False)
    affected_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    affected_rate: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    sample_details: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    recommendation: Mapped[str] = mapped_column(Text, default="", nullable=False)
    datadoctor_code: Mapped[str] = mapped_column(String(64), default="DD_GENERIC", nullable=False)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class AlertRule(Base):
    __tablename__ = "alert_rules"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    rule_type: Mapped[str] = mapped_column(String(64), nullable=False)  # feature_drift | prediction_drift | performance | latency | data_quality | volume
    metric_name: Mapped[str] = mapped_column(String(64), nullable=False)
    operator: Mapped[str] = mapped_column(String(16), default="gte", nullable=False)  # gte | lte | gt | lt
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    severity: Mapped[str] = mapped_column(String(32), default="warning", nullable=False)  # info | warning | critical
    cooldown_minutes: Mapped[int] = mapped_column(Integer, default=30, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    webhook_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    model: Mapped[MLModel] = relationship(back_populates="alert_rules")


class Incident(Base):
    __tablename__ = "incidents"
    __table_args__ = (
        Index("ix_incidents_model_status", "model_id", "status"),
        Index("ix_incidents_fingerprint", "fingerprint", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_id: Mapped[str] = mapped_column(String(36), ForeignKey("models.id", ondelete="CASCADE"), nullable=False)
    model_version_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True)
    alert_rule_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("alert_rules.id", ondelete="SET NULL"), nullable=True)
    evaluation_run_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("evaluation_runs.id", ondelete="SET NULL"), nullable=True)
    fingerprint: Mapped[str] = mapped_column(String(256), nullable=False)
    title: Mapped[str] = mapped_column(String(256), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), default="warning", nullable=False)  # info | warning | critical
    status: Mapped[str] = mapped_column(String(32), default="open", nullable=False)  # open | acknowledged | resolved
    condition_summary: Mapped[str] = mapped_column(Text, nullable=False)
    observed_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    threshold_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    window_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    evidence_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    investigation_steps: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    occurrence_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolution_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)


class BackgroundJob(Base):
    __tablename__ = "background_jobs"
    __table_args__ = (
        Index("ix_bg_jobs_status_created", "status", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("models.id", ondelete="SET NULL"), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)  # queued | running | completed | failed
    payload_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    result_json: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class IngestionFailure(Base):
    """Tracks failed/malformed ingestion attempts for operational and quality telemetry."""
    __tablename__ = "ingestion_failures"
    __table_args__ = (
        Index("ix_ingestion_failures_model_ts", "model_slug", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    model_slug: Mapped[str | None] = mapped_column(String(128), nullable=True)
    reason: Mapped[str] = mapped_column(String(128), nullable=False)
    details: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
