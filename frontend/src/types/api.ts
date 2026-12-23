export type HealthStatus = "healthy" | "warning" | "critical" | "insufficient_data" | "unknown";
export type SeverityLevel = "info" | "warning" | "critical";
export type IncidentStatus = "open" | "acknowledged" | "resolved";
export type ModelTaskType = "binary_classification" | "multiclass_classification" | "regression";

export interface MonitoringConfig {
  drift_window_hours: number;
  min_sample_size: number;
  psi_warning_threshold: number;
  psi_critical_threshold: number;
  ks_alpha: number;
  js_warning_threshold: number;
  js_critical_threshold: number;
  perf_primary_metric: string;
  perf_warning_threshold: number;
  perf_critical_threshold: number;
  latency_p95_warning_ms: number;
  latency_p95_critical_ms: number;
  missing_rate_warning: number;
  missing_rate_critical: number;
  alert_cooldown_minutes: number;
  multiple_testing_correction: "fdr_bh" | "bonferroni" | "none";
  webhook_url: string | null;
}

export interface ModelVersion {
  id: string;
  model_id: string;
  version: string;
  status: string;
  deployed_at: string;
  feature_schema: Record<string, Record<string, any>>;
  output_schema: Record<string, any>;
  mlflow_run_id: string | null;
  mlflow_experiment_name: string | null;
  artifact_path: string | null;
  training_metrics: Record<string, number>;
  is_active: boolean;
  created_at: string;
}

export interface MLModelItem {
  id: string;
  slug: string;
  name: string;
  description: string;
  model_type: ModelTaskType;
  prediction_task: string;
  framework: string;
  owner: string;
  tags: string[];
  is_demo: boolean;
  current_health: HealthStatus;
  created_at: string;
  updated_at: string;
  active_version: string | null;
  versions: ModelVersion[];
  monitoring_config: MonitoringConfig | null;
  prediction_count: number;
  open_incident_count: number;
  last_evaluation_at: string | null;
  last_prediction_at: string | null;
}

export interface DashboardOverview {
  kpis: {
    registered_models: number;
    models_with_issues: number;
    healthy_models: number;
    total_predictions: number;
    predictions_24h: number;
    open_incidents: number;
    critical_incidents: number;
  };
  models: Array<{
    id: string;
    slug: string;
    name: string;
    model_type: ModelTaskType;
    framework: string;
    owner: string;
    is_demo: boolean;
    active_version: string | null;
    health: HealthStatus;
    prediction_count: number;
    open_incidents: number;
    last_evaluation_at: string | null;
    summary: Record<string, any>;
    sparkline: Array<{ at: string; max_psi: number; health: string }>;
  }>;
  recent_drift_events: Array<{
    id: string;
    model_id: string;
    model_slug: string | null;
    model_name: string | null;
    feature_name: string;
    feature_type: string;
    psi: number | null;
    js_divergence: number | null;
    adjusted_p_value: number | null;
    status: HealthStatus;
    sample_size: number;
    computed_at: string;
  }>;
  active_alerts: Array<{
    id: string;
    model_id: string;
    model_slug: string | null;
    model_name: string | null;
    title: string;
    severity: SeverityLevel;
    status: IncidentStatus;
    observed_value: number | null;
    threshold_value: number | null;
    occurrence_count: number;
    created_at: string;
  }>;
  recent_activity: Array<{
    id: string;
    model_id: string;
    model_slug: string | null;
    model_name: string | null;
    trigger_type: string;
    status: string;
    overall_health: HealthStatus;
    sample_size: number;
    labeled_count: number;
    duration_ms: number | null;
    started_at: string;
    completed_at: string | null;
  }>;
  volume_series: Array<{
    bucket: string;
    volume: number;
    errors: number;
    avg_latency_ms: number | null;
  }>;
}

export interface FeatureDriftItem {
  id?: string;
  model_id?: string;
  model_slug?: string;
  model_name?: string;
  feature_name: string;
  feature_type: "numerical" | "categorical";
  method: string;
  statistic: number | null;
  p_value: number | null;
  adjusted_p_value: number | null;
  psi: number | null;
  js_divergence: number | null;
  wasserstein: number | null;
  threshold: number;
  sample_size: number;
  baseline_sample_size: number;
  statistically_significant: boolean;
  practically_significant: boolean;
  status: HealthStatus;
  baseline_dist: Record<string, any>;
  current_dist: Record<string, any>;
  explanation: string;
  computed_at?: string;
}

export interface LatestMonitoringData {
  has_evaluation: boolean;
  evaluation_run?: {
    id: string;
    model_version_id: string;
    reference_dataset_id: string | null;
    trigger_type: string;
    window_start: string;
    window_end: string;
    sample_size: number;
    labeled_count: number;
    overall_health: HealthStatus;
    duration_ms: number | null;
    completed_at: string | null;
    summary: Record<string, any>;
  };
  feature_drifts: FeatureDriftItem[];
  prediction_drift: {
    method: string;
    statistic: number | null;
    p_value: number | null;
    psi: number | null;
    js_divergence: number | null;
    positive_rate_baseline: number | null;
    positive_rate_current: number | null;
    mean_confidence_baseline: number | null;
    mean_confidence_current: number | null;
    low_confidence_rate: number | null;
    baseline_dist: Record<string, any>;
    current_dist: Record<string, any>;
    confidence_dist: Record<string, any>;
    status: HealthStatus;
    explanation: string;
  } | null;
  performance: {
    status: string;
    task_type?: string;
    evaluated_count: number;
    total_predictions?: number;
    ground_truth_coverage: number;
    metrics: Record<string, any>;
    confidence_intervals?: Record<string, any>;
    window_start?: string;
    window_end?: string;
    computed_at?: string;
  };
  data_quality: Array<{
    id: string;
    check_type: string;
    feature_name: string | null;
    severity: SeverityLevel;
    affected_count: number;
    total_count: number;
    affected_rate: number;
    sample_details: Record<string, any>;
    recommendation: string;
    datadoctor_code: string;
  }>;
  operational: {
    total_predictions?: number;
    throughput_per_hour?: number;
    throughput_per_minute?: number;
    failed_ingestion_events?: number;
    last_received_at?: string | null;
    serving_latency?: Record<string, number | null>;
    ingestion_latency?: Record<string, number | null>;
    latency_status?: string;
    latency_note?: string;
    timeline?: Array<{
      bucket: string;
      volume: number;
      avg_latency_ms: number | null;
      p95_latency_ms: number | null;
      schema_errors: number;
    }>;
  };
  recommendations: Array<{
    id: string;
    priority: string;
    category: string;
    title: string;
    rationale: string;
    evidence: string[];
    action_items: string[];
  }>;
}

export interface PredictionEventItem {
  id: string;
  model_id: string;
  model_slug: string | null;
  model_version: string | null;
  prediction_id: string;
  timestamp: string;
  features: Record<string, any>;
  prediction: number | null;
  prediction_label: string | null;
  confidence: number | null;
  latency_ms: number | null;
  ingestion_ms: number | null;
  is_simulated: boolean;
  scenario_tag: string | null;
  has_schema_error: boolean;
  validation_errors: string[];
  actual_value: number | null;
  actual_label: string | null;
  label_timestamp: string | null;
}

export interface IncidentItem {
  id: string;
  model_id: string;
  model_slug: string | null;
  model_name: string | null;
  model_version: string | null;
  alert_rule_id: string | null;
  evaluation_run_id: string | null;
  fingerprint: string;
  title: string;
  severity: SeverityLevel;
  status: IncidentStatus;
  condition_summary: string;
  observed_value: number | null;
  threshold_value: number | null;
  window_start: string | null;
  window_end: string | null;
  evidence_json: Record<string, any>;
  investigation_steps: string[];
  occurrence_count: number;
  acknowledged_at: string | null;
  resolved_at: string | null;
  resolution_note: string | null;
  created_at: string;
  updated_at: string;
}

export interface AlertRuleItem {
  id: string;
  model_id: string;
  name: string;
  rule_type: string;
  metric_name: string;
  operator: string;
  threshold: number;
  severity: SeverityLevel;
  cooldown_minutes: number;
  enabled: boolean;
  webhook_url: string | null;
  created_at: string;
}

export interface BaselineItem {
  id: string;
  model_id: string;
  model_version_id: string;
  name: string;
  source_format: string;
  row_count: number;
  feature_types: Record<string, "numerical" | "categorical">;
  feature_profiles: Record<string, any>;
  prediction_profile: Record<string, any>;
  is_active: boolean;
  notes: string;
  created_at: string;
  superseded_at: string | null;
}
