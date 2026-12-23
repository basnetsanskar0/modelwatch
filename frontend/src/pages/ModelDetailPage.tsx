import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Download,
  Info,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  Upload,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/services/api";
import type { FeatureDriftItem, MonitoringConfig } from "@/types/api";
import {
  Button,
  EmptyState,
  MetricTile,
  Panel,
  PanelHeader,
  Skeleton,
  StatusBadge,
} from "@/components/ui/primitives";
import { DistributionComparisonChart } from "@/components/charts/DistributionComparisonChart";
import { SimulatorBar } from "@/features/simulator/SimulatorBar";
import { formatMetric, formatPercent, formatRelativeTime } from "@/lib/utils";

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "performance", label: "Performance" },
  { id: "data_drift", label: "Data Drift" },
  { id: "prediction_drift", label: "Prediction Drift" },
  { id: "feature_analysis", label: "Feature Analysis" },
  { id: "explainability", label: "Explainability" },
  { id: "operational", label: "Operational" },
  { id: "alerts", label: "Alerts" },
  { id: "settings", label: "Settings" },
] as const;

type TabId = (typeof TABS)[number]["id"];

export function ModelDetailPage() {
  const { modelId = "" } = useParams();
  const qc = useQueryClient();
  const [tab, setTab] = useState<TabId>("overview");
  const [selectedDriftFeat, setSelectedDriftFeat] = useState<FeatureDriftItem | null>(null);
  const [configDraft, setConfigDraft] = useState<MonitoringConfig | null>(null);
  const [baselineFile, setBaselineFile] = useState<File | null>(null);
  const [baselineName, setBaselineName] = useState("Updated Reference Baseline");
  const [baselineNotes, setBaselineNotes] = useState("");
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);

  const { data: model, isLoading: modelLoading } = useQuery({
    queryKey: ["model", modelId],
    queryFn: () => api.getModel(modelId),
    enabled: Boolean(modelId),
  });

  const { data: monitoring, isLoading: monLoading } = useQuery({
    queryKey: ["monitoring-latest", modelId],
    queryFn: () => api.getLatestMonitoring(modelId),
    enabled: Boolean(modelId),
  });

  const { data: historyData } = useQuery({
    queryKey: ["monitoring-history", modelId],
    queryFn: () => api.getMonitoringHistory(modelId),
    enabled: Boolean(modelId),
  });

  const { data: explainData } = useQuery({
    queryKey: ["explain-global", modelId],
    queryFn: () => api.getGlobalExplainability(modelId),
    enabled: Boolean(modelId) && tab === "explainability",
  });

  const { data: baselines = [] } = useQuery({
    queryKey: ["baselines", modelId],
    queryFn: () => api.listBaselines(modelId),
    enabled: Boolean(modelId) && tab === "settings",
  });

  const { data: incidents = [] } = useQuery({
    queryKey: ["incidents", modelId],
    queryFn: () => api.listIncidents({ model_id: modelId }),
    enabled: Boolean(modelId) && tab === "alerts",
  });

  const { data: alertRules = [] } = useQuery({
    queryKey: ["alert-rules", modelId],
    queryFn: () => api.listAlertRules(modelId),
    enabled: Boolean(modelId) && tab === "alerts",
  });

  useEffect(() => {
    if (model?.monitoring_config) {
      setConfigDraft(model.monitoring_config);
    }
  }, [model]);

  useEffect(() => {
    const fds = monitoring?.feature_drifts || [];
    if (fds.length > 0 && (!selectedDriftFeat || !fds.some((f) => f.feature_name === selectedDriftFeat.feature_name))) {
      setSelectedDriftFeat(fds[0]);
    }
  }, [monitoring, selectedDriftFeat]);

  const evalMut = useMutation({
    mutationFn: (runAsync: boolean) => api.triggerEvaluation(modelId, runAsync),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["monitoring-latest", modelId] });
      qc.invalidateQueries({ queryKey: ["monitoring-history", modelId] });
      qc.invalidateQueries({ queryKey: ["model", modelId] });
      qc.invalidateQueries({ queryKey: ["overview"] });
      qc.invalidateQueries({ queryKey: ["incidents"] });
    },
  });

  const configMut = useMutation({
    mutationFn: () => api.updateModelConfig(modelId, configDraft!),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["model", modelId] });
    },
  });

  const baselineMut = useMutation({
    mutationFn: () => api.uploadBaseline(modelId, baselineFile!, baselineName, baselineNotes),
    onSuccess: () => {
      setBaselineFile(null);
      setUploadStatus("Baseline uploaded and archived prior reference cleanly.");
      qc.invalidateQueries({ queryKey: ["baselines", modelId] });
    },
    onError: (err: Error) => setUploadStatus(`Error: ${err.message}`),
  });

  const toggleRuleMut = useMutation({
    mutationFn: ({ id, enabled }: { id: string; enabled: boolean }) =>
      api.toggleAlertRule(id, enabled),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["alert-rules", modelId] }),
  });

  const handleDataDoctorExport = async () => {
    const payload = await api.exportDataDoctor(modelId);
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${model?.slug || modelId}-datadoctor-findings.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (modelLoading || monLoading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-14 w-full" />
        <Skeleton className="h-10 w-full" />
        <Skeleton className="h-72 w-full" />
      </div>
    );
  }

  if (!model) {
    return (
      <Panel className="p-8 text-center">
        <p className="text-sm text-rose-400">Model not found.</p>
        <Link to="/models" className="mt-2 inline-block text-xs text-accent hover:underline">
          ← Back to Model Registry
        </Link>
      </Panel>
    );
  }

  const evalRun = monitoring?.evaluation_run;
  const featureDrifts = monitoring?.feature_drifts || [];
  const predDrift = monitoring?.prediction_drift;
  const perf = monitoring?.performance;
  const dq = monitoring?.data_quality || [];
  const op = monitoring?.operational || {};
  const recs = monitoring?.recommendations || [];
  const history = historyData?.history || [];
  const isRegression = model.model_type === "regression";

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div>
          <Link
            to="/models"
            className="inline-flex items-center gap-1 text-xs text-muted hover:text-foreground mb-1"
          >
            <ArrowLeft className="h-3 w-3" /> Model Registry
          </Link>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-xl font-semibold tracking-tight text-foreground">{model.name}</h1>
            <span className="rounded bg-elevated px-2 py-0.5 font-mono text-xs text-muted border border-border">
              v{model.active_version || "1.0.0"}
            </span>
            <StatusBadge status={model.current_health} />
          </div>
          <p className="text-xs text-muted mt-1 max-w-3xl">{model.description}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <Button
            variant="secondary"
            onClick={() => evalMut.mutate(true)}
            disabled={evalMut.isPending}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${evalMut.isPending ? "animate-spin" : ""}`} />
            Queue Async Job
          </Button>
          <Button
            variant="primary"
            onClick={() => evalMut.mutate(false)}
            disabled={evalMut.isPending}
          >
            {evalMut.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            Run Evaluation Now
          </Button>
        </div>
      </div>

      {/* Inline Simulator if Demo Model */}
      {model.is_demo && <SimulatorBar defaultModelSlug={model.slug} />}

      {/* 9-Tab Bar */}
      <div className="flex flex-wrap gap-0.5 border-b border-border pb-px">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setTab(t.id)}
            className={`shrink-0 px-2.5 py-2 text-xs font-medium border-b-2 transition-colors ${
              tab === t.id
                ? "border-accent text-foreground"
                : "border-transparent text-muted hover:text-foreground"
            }`}
          >
            {t.label}
            {t.id === "feature_analysis" && dq.length > 0 && (
              <span className="ml-1.5 rounded bg-amber-500/20 px-1 py-0.5 font-mono text-[10px] text-amber-400">
                {dq.length}
              </span>
            )}
          </button>
        ))}
      </div>

      {/* TAB 1: OVERVIEW */}
      {tab === "overview" && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <MetricTile
              label="Window Sample Size"
              value={(evalRun?.sample_size ?? model.prediction_count).toLocaleString()}
              subtext={`${evalRun?.labeled_count ?? 0} verified ground-truth labels`}
            />
            <MetricTile
              label="Drifted Features"
              value={evalRun?.summary?.drifted_features_count ?? 0}
              subtext={`Max PSI: ${formatMetric(evalRun?.summary?.max_feature_psi, 3)}`}
              accent={
                (evalRun?.summary?.critical_drift_count ?? 0) > 0
                  ? "critical"
                  : (evalRun?.summary?.warning_drift_count ?? 0) > 0
                  ? "warning"
                  : "healthy"
              }
            />
            <MetricTile
              label={isRegression ? "Verified R² / RMSE" : "Verified F1 / Acc"}
              value={
                perf?.status && perf.status !== "unavailable"
                  ? isRegression
                    ? formatMetric(perf.metrics?.r2, 3)
                    : formatMetric(perf.metrics?.f1, 3)
                  : "Unavailable"
              }
              subtext={`GT coverage: ${formatPercent(perf?.ground_truth_coverage)}`}
              accent={
                perf?.status === "critical"
                  ? "critical"
                  : perf?.status === "warning"
                  ? "warning"
                  : perf?.status === "healthy"
                  ? "healthy"
                  : "default"
              }
            />
            <MetricTile
              label="Serving Latency (P95)"
              value={
                op.serving_latency?.p95_ms != null ? `${op.serving_latency.p95_ms} ms` : "—"
              }
              subtext={`Ingest overhead P95: ${op.ingestion_latency?.p95_ms ?? "—"} ms`}
              accent={
                op.latency_status === "critical"
                  ? "critical"
                  : op.latency_status === "warning"
                  ? "warning"
                  : "healthy"
              }
            />
          </div>

          {/* Evidence-Based Retraining & Investigation Recommendations */}
          <Panel>
            <PanelHeader
              title="Evidence-Backed Investigation & Retraining Recommendations"
              subtitle="Transparent rule-based guidance tied strictly to observed metrics — never automatic retraining from a single drift check"
            />
            <div className="divide-y divide-border">
              {recs.length === 0 ? (
                <div className="p-6 text-xs text-muted text-center">
                  Run an evaluation to generate evidence-backed recommendations.
                </div>
              ) : (
                recs.map((rec) => (
                  <div key={rec.id} className="p-4 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <StatusBadge status={rec.priority} size="xs" />
                        <span className="text-sm font-semibold text-foreground">{rec.title}</span>
                      </div>
                      <span className="font-mono text-[10px] uppercase text-muted">
                        {rec.category}
                      </span>
                    </div>
                    <p className="text-xs text-muted leading-relaxed">{rec.rationale}</p>
                    {rec.evidence?.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {rec.evidence.map((ev, i) => (
                          <span
                            key={i}
                            className="rounded border border-border bg-elevated px-2 py-0.5 font-mono text-[10px] text-foreground"
                          >
                            {ev}
                          </span>
                        ))}
                      </div>
                    )}
                    {rec.action_items?.length > 0 && (
                      <ul className="pt-1 space-y-1 text-xs text-foreground">
                        {rec.action_items.map((a, i) => (
                          <li key={i} className="flex items-start gap-2">
                            <span className="text-accent font-mono">→</span>
                            <span>{a}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                ))
              )}
            </div>
          </Panel>

          {/* Historical Drift & Performance Trajectory */}
          {history.length > 0 && (
            <Panel>
              <PanelHeader
                title="Evaluation History Trajectory"
                subtitle="Max feature PSI over completed evaluation windows"
              />
              <div className="p-4 h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={history.map((h) => ({
                      time: new Date(h.timestamp).toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                      }),
                      max_psi: h.max_psi ?? 0,
                      p95_ms: h.serving_p95_ms ?? 0,
                    }))}
                  >
                    <CartesianGrid strokeDasharray="2 4" stroke="rgba(152,145,134,0.16)" vertical={false} />
                    <XAxis dataKey="time" tick={{ fontSize: 10, fill: "#989186" }} />
                    <YAxis tick={{ fontSize: 10, fill: "#989186" }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "rgb(var(--mw-surface))",
                        border: "1px solid rgb(var(--mw-border-strong))",
                        borderRadius: "8px",
                        fontSize: "11.5px",
                        color: "rgb(var(--mw-fg))",
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="max_psi"
                      name="Max Feature PSI"
                      stroke="#F2B84B"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          )}
        </div>
      )}

      {/* TAB 2: PERFORMANCE */}
      {tab === "performance" && (
        <div className="space-y-4">
          {!perf || perf.status === "unavailable" ? (
            <EmptyState
              icon={<ShieldAlert className="h-5 w-5 text-amber-400" />}
              title="Ground-Truth Performance Unavailable"
              description={`Evaluated ${perf?.evaluated_count ?? 0} labeled prediction(s) (${formatPercent(
                perf?.ground_truth_coverage
              )} coverage). ModelWatch never fabricates accuracy or substitutes prediction confidence for verified labels. Submit actual outcomes via POST /api/v1/ground-truth/batch.`}
            />
          ) : isRegression ? (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                <MetricTile
                  label="R-Squared (R²)"
                  value={formatMetric(perf.metrics.r2, 4)}
                  subtext={`Evaluated n=${perf.evaluated_count} (${formatPercent(perf.ground_truth_coverage)} GT)`}
                  accent={perf.status as any}
                />
                <MetricTile
                  label="RMSE"
                  value={formatMetric(perf.metrics.rmse, 3)}
                  subtext="Root Mean Squared Error"
                />
                <MetricTile
                  label="MAE (95% CI)"
                  value={formatMetric(perf.metrics.mae, 3)}
                  subtext={
                    perf.confidence_intervals?.mae_95
                      ? `CI: [${perf.confidence_intervals.mae_95[0].toFixed(2)}, ${perf.confidence_intervals.mae_95[1].toFixed(2)}]`
                      : undefined
                  }
                />
                <MetricTile
                  label="Residual Bias (Mean)"
                  value={formatMetric(perf.metrics.residual_mean, 3)}
                  subtext={`Std dev: ${formatMetric(perf.metrics.residual_std, 3)}`}
                />
              </div>
              {perf.metrics.residual_distribution && (
                <Panel>
                  <PanelHeader
                    title="Residual Error Distribution (Actual − Predicted)"
                    subtitle="Centered around 0 indicates unbiased regression predictions"
                  />
                  <div className="p-4 h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={(perf.metrics.residual_distribution.counts || []).map(
                          (cnt: number, i: number) => ({
                            bin: `${perf.metrics.residual_distribution.bins[i]}`,
                            count: cnt,
                          })
                        )}
                      >
                        <CartesianGrid strokeDasharray="2 4" stroke="rgba(152,145,134,0.16)" vertical={false} />
                        <XAxis dataKey="bin" tick={{ fontSize: 10, fill: "#989186" }} />
                        <YAxis tick={{ fontSize: 10, fill: "#989186" }} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "rgb(var(--mw-surface))",
                            border: "1px solid rgb(var(--mw-border-strong))",
                            borderRadius: "8px",
                            fontSize: "11.5px",
                            color: "rgb(var(--mw-fg))",
                          }}
                        />
                        <Bar dataKey="count" name="Residuals" fill="#9B8AFB" radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </Panel>
              )}
            </>
          ) : (
            <>
              <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
                <MetricTile
                  label="Accuracy (95% CI)"
                  value={formatPercent(perf.metrics.accuracy)}
                  subtext={
                    perf.confidence_intervals?.accuracy_95
                      ? `[${(perf.confidence_intervals.accuracy_95[0] * 100).toFixed(1)}%, ${(perf.confidence_intervals.accuracy_95[1] * 100).toFixed(1)}%]`
                      : undefined
                  }
                  accent={perf.status as any}
                />
                <MetricTile label="Precision" value={formatPercent(perf.metrics.precision)} />
                <MetricTile label="Recall" value={formatPercent(perf.metrics.recall)} />
                <MetricTile label="F1 Score" value={formatMetric(perf.metrics.f1, 4)} />
                <MetricTile
                  label="ROC-AUC / Brier"
                  value={formatMetric(perf.metrics.roc_auc, 3)}
                  subtext={`Brier: ${formatMetric(perf.metrics.brier_score, 3)} • ECE: ${formatMetric(perf.metrics.ece, 3)}`}
                />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {/* Confusion Matrix */}
                {perf.metrics.confusion_matrix && (
                  <Panel>
                    <PanelHeader
                      title="Confusion Matrix"
                      subtitle={`Evaluated ${perf.evaluated_count} labeled predictions (${formatPercent(perf.ground_truth_coverage)} coverage)`}
                    />
                    <div className="p-4">
                      <table className="w-full text-center font-mono text-xs border-collapse">
                        <thead>
                          <tr>
                            <th className="p-2 text-muted text-[10px]">Actual \ Pred</th>
                            {perf.metrics.confusion_matrix.labels.map((lbl: string) => (
                              <th key={lbl} className="p-2 text-muted">
                                Pred {lbl}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {perf.metrics.confusion_matrix.matrix.map(
                            (row: number[], rIdx: number) => (
                              <tr key={rIdx}>
                                <td className="p-2 text-muted font-semibold">
                                  Actual {perf.metrics.confusion_matrix.labels[rIdx]}
                                </td>
                                {row.map((val, cIdx) => (
                                  <td
                                    key={cIdx}
                                    className={`p-4 border border-border rounded font-semibold text-sm ${
                                      rIdx === cIdx
                                        ? "bg-emerald-500/15 text-emerald-300"
                                        : "bg-rose-500/12 text-rose-300"
                                    }`}
                                  >
                                    {val}
                                  </td>
                                ))}
                              </tr>
                            )
                          )}
                        </tbody>
                      </table>
                    </div>
                  </Panel>
                )}

                {/* Calibration Curve */}
                {perf.metrics.calibration_bins?.length > 0 && (
                  <Panel>
                    <PanelHeader
                      title="Probability Calibration Curve"
                      subtitle="Mean predicted probability vs. observed positive frequency"
                    />
                    <div className="p-4 h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={perf.metrics.calibration_bins}>
                          <CartesianGrid strokeDasharray="2 4" stroke="rgba(152,145,134,0.16)" />
                          <XAxis dataKey="bin" tick={{ fontSize: 10, fill: "#989186" }} />
                          <YAxis domain={[0, 1]} tick={{ fontSize: 10, fill: "#989186" }} />
                          <Tooltip
                            contentStyle={{
                              backgroundColor: "rgb(var(--mw-surface))",
                              border: "1px solid rgb(var(--mw-border-strong))",
                              borderRadius: "8px",
                              fontSize: "11.5px",
                              color: "rgb(var(--mw-fg))",
                            }}
                          />
                          <Line
                            type="monotone"
                            dataKey="mean_predicted_prob"
                            name="Expected (Ideal)"
                            stroke="#989186"
                            strokeDasharray="4 4"
                            dot={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="observed_positive_rate"
                            name="Observed Positive Rate"
                            stroke="#5EE0A8"
                            strokeWidth={2}
                            dot={{ r: 3 }}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </Panel>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB 3: DATA DRIFT */}
      {tab === "data_drift" && (
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-4">
          <Panel className="lg:col-span-3 overflow-x-auto">
            <PanelHeader
              title="Feature Drift Summary"
              subtitle="FDR-adjusted significance paired with PSI / JS / Wasserstein practical effect sizes"
            />
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-border bg-elevated/40 text-[10px] uppercase tracking-wider text-muted">
                  <th className="px-3 py-2">Feature</th>
                  <th className="px-3 py-2">PSI</th>
                  <th className="px-3 py-2">JS Div</th>
                  <th className="px-3 py-2">Adj p-val</th>
                  <th className="px-3 py-2">n</th>
                  <th className="px-3 py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border font-mono">
                {featureDrifts.map((fd) => (
                  <tr
                    key={fd.feature_name}
                    onClick={() => setSelectedDriftFeat(fd)}
                    className={`cursor-pointer transition-colors ${
                      selectedDriftFeat?.feature_name === fd.feature_name
                        ? "bg-accent/15"
                        : "hover:bg-elevated/40"
                    }`}
                  >
                    <td className="px-3 py-2.5">
                      <div className="font-semibold text-foreground">{fd.feature_name}</div>
                      <div className="text-[10px] text-muted">{fd.feature_type}</div>
                    </td>
                    <td className="px-3 py-2.5 text-foreground">{formatMetric(fd.psi, 3)}</td>
                    <td className="px-3 py-2.5 text-muted">{formatMetric(fd.js_divergence, 3)}</td>
                    <td className="px-3 py-2.5 text-muted">{formatMetric(fd.adjusted_p_value, 4)}</td>
                    <td className="px-3 py-2.5 text-muted">{fd.sample_size}</td>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={fd.status} size="xs" />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Panel>

          <Panel className="lg:col-span-2">
            <PanelHeader
              title={selectedDriftFeat ? selectedDriftFeat.feature_name : "Select Feature"}
              subtitle="Baseline (indigo) vs. Current Window (amber)"
              action={selectedDriftFeat && <StatusBadge status={selectedDriftFeat.status} size="xs" />}
            />
            <div className="p-4 space-y-3">
              {selectedDriftFeat ? (
                <>
                  <DistributionComparisonChart
                    baselineDist={selectedDriftFeat.baseline_dist}
                    currentDist={selectedDriftFeat.current_dist}
                    height={220}
                  />
                  <div className="rounded-md border border-border bg-elevated/60 p-3 text-xs text-muted">
                    {selectedDriftFeat.explanation}
                  </div>
                </>
              ) : (
                <div className="text-xs text-muted py-12 text-center">
                  No drift features evaluated yet.
                </div>
              )}
            </div>
          </Panel>
        </div>
      )}

      {/* TAB 4: PREDICTION DRIFT */}
      {tab === "prediction_drift" && (
        <div className="space-y-4">
          <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/10 p-3.5 text-xs text-indigo-200 flex gap-2.5">
            <Info className="h-4 w-4 text-indigo-400 shrink-0 mt-0.5" />
            <span>
              <strong>Prediction Drift ≠ Performance Degradation:</strong> Changes in output frequencies or confidence distributions indicate altered serving behavior or shifted input traffic, but do NOT prove accuracy has fallen without verified ground-truth labels.
            </span>
          </div>

          {!predDrift ? (
            <EmptyState
              icon={<Info className="h-5 w-5" />}
              title="Prediction drift not yet computed"
              description="Upload a reference baseline containing baseline predictions and trigger an evaluation."
            />
          ) : (
            <>
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                <MetricTile
                  label="Output PSI"
                  value={formatMetric(predDrift.psi, 4)}
                  subtext={`JS Divergence: ${formatMetric(predDrift.js_divergence, 4)}`}
                  accent={predDrift.status as any}
                />
                <MetricTile
                  label="Positive Rate"
                  value={formatPercent(predDrift.positive_rate_current)}
                  subtext={`Baseline: ${formatPercent(predDrift.positive_rate_baseline)}`}
                />
                <MetricTile
                  label="Mean Confidence"
                  value={formatMetric(predDrift.mean_confidence_current, 3)}
                  subtext={`Baseline: ${formatMetric(predDrift.mean_confidence_baseline, 3)}`}
                />
                <MetricTile
                  label="Low-Confidence Rate (<0.6)"
                  value={formatPercent(predDrift.low_confidence_rate)}
                  subtext="Fraction of uncertain scores"
                />
              </div>

              <Panel>
                <PanelHeader
                  title="Prediction Output Distribution: Baseline vs. Production"
                  subtitle={predDrift.method}
                  action={<StatusBadge status={predDrift.status} />}
                />
                <div className="p-4">
                  <DistributionComparisonChart
                    baselineDist={predDrift.baseline_dist}
                    currentDist={predDrift.current_dist}
                    height={250}
                  />
                  <p className="mt-3 text-xs text-muted">{predDrift.explanation}</p>
                </div>
              </Panel>
            </>
          )}
        </div>
      )}

      {/* TAB 5: FEATURE ANALYSIS (DATA QUALITY + DATADOCTOR) */}
      {tab === "feature_analysis" && (
        <Panel>
          <PanelHeader
            title="Production Data Quality & Schema Diagnostics"
            subtitle="Automated checks for missingness, type mismatches, out-of-range values, unknown categories, duplicates, and schema drift"
            action={
              <Button variant="secondary" size="sm" onClick={handleDataDoctorExport}>
                <Download className="h-3.5 w-3.5" /> Export DataDoctor JSON
              </Button>
            }
          />
          {dq.length === 0 ? (
            <div className="p-10 text-center text-xs text-muted flex flex-col items-center gap-2">
              <CheckCircle2 className="h-6 w-6 text-emerald-400" />
              No data quality violations detected in the current production window.
            </div>
          ) : (
            <div className="divide-y divide-border">
              {dq.map((f) => (
                <div key={f.id} className="p-4 space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <StatusBadge status={f.severity} size="xs" />
                      <span className="font-mono text-xs font-semibold text-foreground">
                        {f.check_type}
                      </span>
                      {f.feature_name && (
                        <span className="rounded bg-elevated px-1.5 py-0.5 font-mono text-[11px] text-accent">
                          {f.feature_name}
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-2 font-mono text-[11px] text-muted">
                      <span>
                        {f.affected_count}/{f.total_count} ({formatPercent(f.affected_rate)})
                      </span>
                      <span className="rounded border border-border bg-canvas px-1.5 py-0.5 text-[10px]">
                        {f.datadoctor_code}
                      </span>
                    </div>
                  </div>
                  <p className="text-xs text-muted">{f.recommendation}</p>
                </div>
              ))}
            </div>
          )}
        </Panel>
      )}

      {/* TAB 6: EXPLAINABILITY (SHAP) */}
      {tab === "explainability" && (
        <div className="space-y-4">
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3.5 text-xs text-amber-200 flex gap-2.5">
            <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <strong>SHAP Limitations:</strong> Feature attributions reflect observational model sensitivity relative to a background distribution — they do <em>not</em> establish real-world causation and can split weight across correlated proxies.
            </div>
          </div>

          <Panel>
            <PanelHeader
              title={
                <span className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-accent" />
                  Global Feature Importance ({explainData?.mode === "shap" ? `Real ${explainData.explainer_type}` : "Statistical Diagnostics Fallback"})
                </span>
              }
              subtitle={
                explainData?.artifact_available
                  ? `Computed over ${explainData.sample_count} recent production events (base value ${explainData.base_value})`
                  : explainData?.reason || "Loading explanations..."
              }
            />
            <div className="p-4">
              {!explainData ? (
                <div className="py-10 text-center text-xs text-muted">Computing feature attributions...</div>
              ) : explainData.global_importance?.length > 0 ? (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-center">
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        layout="vertical"
                        data={explainData.global_importance}
                        margin={{ top: 4, right: 16, left: 20, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="2 4" stroke="rgba(152,145,134,0.16)" horizontal={false} />
                        <XAxis type="number" tick={{ fontSize: 10, fill: "#989186" }} />
                        <YAxis
                          type="category"
                          dataKey="feature"
                          width={130}
                          tick={{ fontSize: 11, fill: "rgb(var(--mw-fg))" }}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "rgb(var(--mw-surface))",
                            border: "1px solid rgb(var(--mw-border-strong))",
                            borderRadius: "8px",
                            fontSize: "11.5px",
                            color: "rgb(var(--mw-fg))",
                          }}
                        />
                        <Bar
                          dataKey={
                            explainData.mode === "shap" ? "mean_abs_shap" : "statistical_association"
                          }
                          name={explainData.mode === "shap" ? "Mean |SHAP|" : "Spearman / η Assoc."}
                          fill="#9B8AFB"
                          radius={[0, 4, 4, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="space-y-2">
                    <div className="text-xs font-semibold text-muted uppercase tracking-wider">
                      Importance × Drift Exposure
                    </div>
                    {explainData.global_importance.map((row: any) => (
                      <div
                        key={row.feature}
                        className="flex items-center justify-between rounded-md border border-border bg-elevated/50 px-3 py-2 font-mono text-xs"
                      >
                        <span className="text-foreground">{row.feature}</span>
                        <div className="flex items-center gap-3">
                          <span className="text-accent">
                            {explainData.mode === "shap"
                              ? `|SHAP| ${row.mean_abs_shap}`
                              : `Assoc ${row.statistical_association}`}
                          </span>
                          <span className="text-muted">
                            PSI {formatMetric(row.drift_psi, 3)}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="py-8 text-center text-xs text-muted">No samples available yet.</div>
              )}
            </div>
          </Panel>
        </div>
      )}

      {/* TAB 7: OPERATIONAL METRICS */}
      {tab === "operational" && (
        <div className="space-y-4">
          <div className="rounded-lg border border-border bg-surface px-4 py-2.5 text-xs text-muted flex items-center gap-2">
            <Info className="h-4 w-4 text-accent shrink-0" />
            <span>
              {op.latency_note ||
                "Model-serving latency (latency_ms) is tracked independently from ModelWatch ingestion processing time (ingestion_ms)."}
            </span>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
            <MetricTile
              label="Serving P50"
              value={op.serving_latency?.p50_ms != null ? `${op.serving_latency.p50_ms} ms` : "—"}
              subtext={`Avg: ${op.serving_latency?.avg_ms ?? "—"} ms`}
            />
            <MetricTile
              label="Serving P95"
              value={op.serving_latency?.p95_ms != null ? `${op.serving_latency.p95_ms} ms` : "—"}
              accent={
                op.latency_status === "critical"
                  ? "critical"
                  : op.latency_status === "warning"
                  ? "warning"
                  : "healthy"
              }
            />
            <MetricTile
              label="Serving P99"
              value={op.serving_latency?.p99_ms != null ? `${op.serving_latency.p99_ms} ms` : "—"}
            />
            <MetricTile
              label="Ingestion P95"
              value={op.ingestion_latency?.p95_ms != null ? `${op.ingestion_latency.p95_ms} ms` : "—"}
              subtext="ModelWatch API overhead"
            />
            <MetricTile
              label="Throughput / Failed"
              value={`${op.throughput_per_hour ?? 0}/hr`}
              subtext={`${op.failed_ingestion_events ?? 0} failed ingest events`}
            />
          </div>

          {op.timeline && op.timeline.length > 0 && (
            <Panel>
              <PanelHeader
                title="Serving P95 Latency & Prediction Volume Timeline"
                subtitle={`Last received prediction: ${formatRelativeTime(op.last_received_at)}`}
              />
              <div className="p-4 h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={op.timeline}>
                    <CartesianGrid strokeDasharray="2 4" stroke="rgba(152,145,134,0.16)" vertical={false} />
                    <XAxis dataKey="bucket" tick={{ fontSize: 10, fill: "#989186" }} />
                    <YAxis tick={{ fontSize: 10, fill: "#989186" }} unit="ms" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "rgb(var(--mw-surface))",
                        border: "1px solid rgb(var(--mw-border-strong))",
                        borderRadius: "8px",
                        fontSize: "11.5px",
                        color: "rgb(var(--mw-fg))",
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="avg_latency_ms"
                      name="Avg Serving (ms)"
                      stroke="#9B8AFB"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="p95_latency_ms"
                      name="P95 Serving (ms)"
                      stroke="#F2B84B"
                      strokeWidth={2}
                      dot={{ r: 2 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          )}
        </div>
      )}

      {/* TAB 8: ALERTS */}
      {tab === "alerts" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Panel>
            <PanelHeader
              title="Model Alert Rules"
              subtitle="Toggle monitoring alert rules and cooldown policies"
            />
            <div className="divide-y divide-border">
              {alertRules.map((r) => (
                <div key={r.id} className="px-4 py-3 flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-foreground">{r.name}</div>
                    <div className="font-mono text-[11px] text-muted mt-0.5">
                      {r.rule_type} • {r.metric_name} {r.operator} {r.threshold} • cooldown {r.cooldown_minutes}m
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <StatusBadge status={r.severity} size="xs" />
                    <Button
                      size="sm"
                      variant={r.enabled ? "secondary" : "ghost"}
                      onClick={() => toggleRuleMut.mutate({ id: r.id, enabled: !r.enabled })}
                    >
                      {r.enabled ? "Enabled" : "Muted"}
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          </Panel>

          <Panel>
            <PanelHeader
              title="Model Incident History"
              subtitle="Triggered incidents scoped to this model"
              action={
                <Link to="/incidents" className="text-xs text-accent hover:underline">
                  Manage all →
                </Link>
              }
            />
            <div className="divide-y divide-border max-h-96 overflow-y-auto">
              {incidents.length === 0 ? (
                <div className="p-8 text-center text-xs text-muted">No incidents recorded.</div>
              ) : (
                incidents.map((inc) => (
                  <div key={inc.id} className="px-4 py-3 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-foreground">{inc.title}</span>
                      <StatusBadge status={inc.status} size="xs" />
                    </div>
                    <div className="font-mono text-[11px] text-muted">
                      {inc.condition_summary}
                    </div>
                  </div>
                ))
              )}
            </div>
          </Panel>
        </div>
      )}

      {/* TAB 9: SETTINGS & BASELINE MANAGEMENT */}
      {tab === "settings" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Threshold Config */}
          <Panel>
            <PanelHeader
              title="Monitoring Thresholds & Windows"
              subtitle="Tune statistical thresholds, minimum sample sizes, and webhook alerts"
            />
            {configDraft && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  configMut.mutate();
                }}
                className="p-4 space-y-3 text-xs"
              >
                <div className="grid grid-cols-2 gap-3">
                  <NumField
                    label="Drift Window (hours)"
                    value={configDraft.drift_window_hours}
                    onChange={(v) => setConfigDraft({ ...configDraft, drift_window_hours: v })}
                  />
                  <NumField
                    label="Min Sample Size"
                    value={configDraft.min_sample_size}
                    onChange={(v) => setConfigDraft({ ...configDraft, min_sample_size: v })}
                  />
                  <NumField
                    label="PSI Warning"
                    step={0.01}
                    value={configDraft.psi_warning_threshold}
                    onChange={(v) => setConfigDraft({ ...configDraft, psi_warning_threshold: v })}
                  />
                  <NumField
                    label="PSI Critical"
                    step={0.01}
                    value={configDraft.psi_critical_threshold}
                    onChange={(v) => setConfigDraft({ ...configDraft, psi_critical_threshold: v })}
                  />
                  <NumField
                    label="Latency P95 Warn (ms)"
                    value={configDraft.latency_p95_warning_ms}
                    onChange={(v) => setConfigDraft({ ...configDraft, latency_p95_warning_ms: v })}
                  />
                  <NumField
                    label="Alert Cooldown (min)"
                    value={configDraft.alert_cooldown_minutes}
                    onChange={(v) => setConfigDraft({ ...configDraft, alert_cooldown_minutes: v })}
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-muted mb-1">
                    Optional Alert Webhook URL
                  </label>
                  <input
                    type="url"
                    value={configDraft.webhook_url || ""}
                    onChange={(e) =>
                      setConfigDraft({ ...configDraft, webhook_url: e.target.value || null })
                    }
                    placeholder="https://hooks.slack.com/services/..."
                    className="h-8 w-full rounded-md border border-border-strong bg-elevated px-2.5 font-mono text-xs text-foreground"
                  />
                </div>
                <div className="flex items-center justify-between pt-2">
                  <span className="text-emerald-400 font-mono text-[11px]">
                    {configMut.isSuccess ? "Configuration saved." : ""}
                  </span>
                  <Button type="submit" variant="primary" disabled={configMut.isPending}>
                    Save Configuration
                  </Button>
                </div>
              </form>
            )}
          </Panel>

          {/* Baseline Upload & History */}
          <Panel>
            <PanelHeader
              title="Reference Baseline Management"
              subtitle="Explicitly upload or replace CSV / Parquet / JSON baselines — prior baselines are archived, never silently altered"
            />
            <div className="p-4 space-y-4">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  if (baselineFile) baselineMut.mutate();
                }}
                className="space-y-2.5 rounded-md border border-border bg-elevated/50 p-3"
              >
                <div className="text-xs font-semibold">Upload New Reference Baseline</div>
                <input
                  type="text"
                  value={baselineName}
                  onChange={(e) => setBaselineName(e.target.value)}
                  placeholder="Baseline Name"
                  className="h-8 w-full rounded-md border border-border-strong bg-surface px-2.5 text-xs text-foreground"
                />
                <input
                  type="text"
                  value={baselineNotes}
                  onChange={(e) => setBaselineNotes(e.target.value)}
                  placeholder="Reason for baseline replacement..."
                  className="h-8 w-full rounded-md border border-border-strong bg-surface px-2.5 text-xs text-foreground"
                />
                <input
                  type="file"
                  accept=".csv,.parquet,.json"
                  onChange={(e) => setBaselineFile(e.target.files?.[0] || null)}
                  className="block w-full text-xs text-muted file:mr-3 file:rounded file:border-0 file:bg-accent/20 file:px-2.5 file:py-1 file:text-xs file:text-accent"
                />
                <Button
                  type="submit"
                  variant="primary"
                  disabled={!baselineFile || baselineMut.isPending}
                >
                  <Upload className="h-3.5 w-3.5" />
                  {baselineMut.isPending ? "Uploading..." : "Upload & Replace Active Baseline"}
                </Button>
                {uploadStatus && (
                  <div className="font-mono text-[11px] text-muted">{uploadStatus}</div>
                )}
              </form>

              <div className="space-y-2">
                <div className="text-xs font-semibold text-muted uppercase tracking-wider">
                  Baseline History ({baselines.length})
                </div>
                {baselines.map((b) => (
                  <div
                    key={b.id}
                    className="rounded-md border border-border bg-canvas px-3 py-2.5 text-xs space-y-1"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-foreground">{b.name}</span>
                      <StatusBadge status={b.is_active ? "active" : "archived"} size="xs" />
                    </div>
                    <div className="font-mono text-[11px] text-muted">
                      {b.row_count.toLocaleString()} rows • {b.source_format.toUpperCase()} •{" "}
                      {new Date(b.created_at).toLocaleString()}
                    </div>
                    {b.notes && <div className="text-[11px] text-muted">{b.notes}</div>}
                  </div>
                ))}
              </div>
            </div>
          </Panel>
        </div>
      )}
    </div>
  );
}

function NumField({
  label,
  value,
  step = 1,
  onChange,
}: {
  label: string;
  value: number;
  step?: number;
  onChange: (v: number) => void;
}) {
  return (
    <div>
      <label className="block text-[11px] text-muted mb-1">{label}</label>
      <input
        type="number"
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-8 w-full rounded-md border border-border-strong bg-elevated px-2.5 font-mono text-xs text-foreground"
      />
    </div>
  );
}
