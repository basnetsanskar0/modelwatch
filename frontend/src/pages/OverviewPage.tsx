import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Boxes,
  CheckCircle2,
  Clock,
  ShieldAlert,
  Waves,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/services/api";
import {
  MetricTile,
  Panel,
  PanelHeader,
  Skeleton,
  StatusBadge,
} from "@/components/ui/primitives";
import { SimulatorBar } from "@/features/simulator/SimulatorBar";
import { formatMetric, formatRelativeTime } from "@/lib/utils";

export function OverviewPage() {
  const { data, isLoading, error } = useQuery({
    queryKey: ["overview"],
    queryFn: api.getOverview,
  });

  if (isLoading) {
    return (
      <div className="space-y-5">
        <Skeleton className="h-16 w-full" />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <Skeleton key={i} className="h-24" />
          ))}
        </div>
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <Panel className="p-6 text-center">
        <p className="text-sm text-rose-400">
          Failed to connect to ModelWatch API: {(error as Error)?.message}
        </p>
      </Panel>
    );
  }

  const { kpis, models, recent_drift_events, active_alerts, recent_activity, volume_series } = data;

  return (
    <div className="space-y-5">
      {/* Page Title */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-foreground">
            Model Health Command Center
          </h1>
          <p className="text-xs text-muted mt-0.5">
            Real-time statistical drift, verified ground-truth performance, data integrity, and operational telemetry.
          </p>
        </div>
        <Link
          to="/models"
          className="inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline"
        >
          Manage Model Registry <ArrowUpRight className="h-3.5 w-3.5" />
        </Link>
      </div>

      {/* Controllable Demo Simulator */}
      <SimulatorBar />

      {/* Top KPI Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricTile
          label="Registered Models"
          value={kpis.registered_models}
          subtext={`${kpis.healthy_models} healthy • ${kpis.models_with_issues} requiring attention`}
          accent="default"
          icon={<Boxes className="h-4 w-4" />}
        />
        <MetricTile
          label="Models With Issues"
          value={kpis.models_with_issues}
          subtext={
            kpis.models_with_issues > 0
              ? "Active drift, quality, or performance flags"
              : "All monitored models within bounds"
          }
          accent={kpis.models_with_issues > 0 ? "warning" : "healthy"}
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <MetricTile
          label="Prediction Volume"
          value={kpis.total_predictions.toLocaleString()}
          subtext={`${kpis.predictions_24h.toLocaleString()} events in last 24h`}
          accent="default"
          icon={<Activity className="h-4 w-4" />}
        />
        <MetricTile
          label="Open Incidents"
          value={kpis.open_incidents}
          subtext={`${kpis.critical_incidents} critical severity`}
          accent={kpis.critical_incidents > 0 ? "critical" : kpis.open_incidents > 0 ? "warning" : "healthy"}
          icon={<AlertTriangle className="h-4 w-4" />}
        />
      </div>

      {/* Model Status Summaries + Volume Telemetry */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        {/* Monitored Models Grid */}
        <Panel className="xl:col-span-2">
          <PanelHeader
            title="Monitored Models"
            subtitle="Live health derived from latest completed statistical evaluation runs"
            action={
              <Link to="/compare" className="text-xs text-accent hover:underline">
                Compare versions →
              </Link>
            }
          />
          <div className="divide-y divide-border">
            {models.map((m) => {
              const perfMetrics = m.summary?.performance_metrics || {};
              const primaryPerfLabel =
                m.model_type === "regression"
                  ? `R² ${formatMetric(perfMetrics.r2, 3)}`
                  : `F1 ${formatMetric(perfMetrics.f1, 3)}`;
              const perfAvailable = m.summary?.performance_status && m.summary.performance_status !== "unavailable";

              return (
                <Link
                  key={m.id}
                  to={`/models/${m.slug}`}
                  className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 px-4 py-3.5 hover:bg-elevated/50 transition-colors"
                >
                  <div className="min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-foreground">{m.name}</span>
                      <span className="rounded bg-elevated px-1.5 py-0.5 font-mono text-[10px] text-muted border border-border">
                        v{m.active_version || "1.0.0"}
                      </span>
                      {m.is_demo && (
                        <span className="rounded bg-accent/10 px-1.5 py-0.5 font-mono text-[10px] text-accent border border-accent/20">
                          DEMO
                        </span>
                      )}
                      <StatusBadge status={m.health} size="xs" />
                    </div>
                    <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-muted">
                      <span>{m.model_type.replace("_", " ")}</span>
                      <span>•</span>
                      <span>{m.prediction_count.toLocaleString()} preds</span>
                      <span>•</span>
                      <span>
                        max PSI:{" "}
                        <strong className="text-foreground">
                          {formatMetric(m.summary?.max_feature_psi, 3)}
                        </strong>
                      </span>
                      <span>•</span>
                      <span>
                        perf:{" "}
                        <strong className="text-foreground">
                          {perfAvailable ? primaryPerfLabel : "Unlabeled"}
                        </strong>
                      </span>
                      {m.summary?.serving_latency_p95_ms != null && (
                        <>
                          <span>•</span>
                          <span>P95: {m.summary.serving_latency_p95_ms}ms</span>
                        </>
                      )}
                    </div>
                  </div>

                  {/* Mini PSI Drift Sparkline */}
                  <div className="flex items-center gap-4 shrink-0">
                    {m.sparkline && m.sparkline.length > 1 && (
                      <div className="h-9 w-24">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={m.sparkline}>
                            <Line
                              type="monotone"
                              dataKey="max_psi"
                              stroke={
                                m.health === "critical"
                                  ? "#EF4444"
                                  : m.health === "warning"
                                  ? "#F59E0B"
                                  : "#10B981"
                              }
                              strokeWidth={1.75}
                              dot={false}
                            />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                    <div className="text-right font-mono text-[11px] text-muted">
                      <div>{formatRelativeTime(m.last_evaluation_at)}</div>
                      {m.open_incidents > 0 && (
                        <div className="text-rose-400">{m.open_incidents} alert(s)</div>
                      )}
                    </div>
                  </div>
                </Link>
              );
            })}
          </div>
        </Panel>

        {/* Prediction Volume Over Time */}
        <Panel>
          <PanelHeader
            title="Ingestion Throughput"
            subtitle="Hourly prediction events across all models"
          />
          <div className="p-4">
            <div className="h-56 w-full">
              {volume_series.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={volume_series} margin={{ top: 6, right: 6, left: -20, bottom: 0 }}>
                    <defs>
                      <linearGradient id="volGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#6366F1" stopOpacity={0.35} />
                        <stop offset="95%" stopColor="#6366F1" stopOpacity={0.0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" vertical={false} />
                    <XAxis dataKey="bucket" tick={{ fontSize: 10, fill: "#8A94A8" }} tickLine={false} axisLine={false} />
                    <YAxis tick={{ fontSize: 10, fill: "#8A94A8" }} tickLine={false} axisLine={false} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#101218",
                        border: "1px solid #2A3040",
                        borderRadius: "8px",
                        fontSize: "11px",
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="volume"
                      name="Predictions"
                      stroke="#6366F1"
                      strokeWidth={2}
                      fill="url(#volGrad)"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              ) : (
                <div className="flex h-full items-center justify-center text-xs text-muted">
                  No recent events recorded.
                </div>
              )}
            </div>
          </div>
        </Panel>
      </div>

      {/* Lower 3-Column Operational Feed */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Recent Drift Events */}
        <Panel>
          <PanelHeader
            title="Recent Feature Drift"
            subtitle="Practically significant baseline shifts"
            action={
              <Link to="/drift" className="text-xs text-accent hover:underline">
                Explorer →
              </Link>
            }
          />
          <div className="divide-y divide-border max-h-72 overflow-y-auto">
            {recent_drift_events.length === 0 ? (
              <div className="p-6 text-center text-xs text-muted flex flex-col items-center gap-2">
                <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                No active feature drift alerts across models.
              </div>
            ) : (
              recent_drift_events.slice(0, 7).map((d) => (
                <Link
                  key={d.id}
                  to={`/models/${d.model_slug}`}
                  className="flex items-center justify-between px-4 py-2.5 hover:bg-elevated/50 transition-colors"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <Waves className="h-3.5 w-3.5 text-amber-400 shrink-0" />
                      <span className="font-mono text-xs font-medium text-foreground truncate">
                        {d.feature_name}
                      </span>
                    </div>
                    <div className="text-[11px] text-muted truncate mt-0.5">
                      {d.model_name} • n={d.sample_size}
                    </div>
                  </div>
                  <div className="text-right shrink-0 space-y-0.5">
                    <div className="font-mono text-xs text-foreground">
                      PSI {formatMetric(d.psi, 3)}
                    </div>
                    <StatusBadge status={d.status} size="xs" />
                  </div>
                </Link>
              ))
            )}
          </div>
        </Panel>

        {/* Open Incidents */}
        <Panel>
          <PanelHeader
            title="Active Incidents"
            subtitle="Deduplicated alert triggers with evidence"
            action={
              <Link to="/incidents" className="text-xs text-accent hover:underline">
                All alerts →
              </Link>
            }
          />
          <div className="divide-y divide-border max-h-72 overflow-y-auto">
            {active_alerts.length === 0 ? (
              <div className="p-6 text-center text-xs text-muted flex flex-col items-center gap-2">
                <CheckCircle2 className="h-5 w-5 text-emerald-400" />
                Zero open incidents.
              </div>
            ) : (
              active_alerts.slice(0, 7).map((inc) => (
                <Link
                  key={inc.id}
                  to="/incidents"
                  className="block px-4 py-2.5 hover:bg-elevated/50 transition-colors"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-foreground truncate">
                      {inc.title}
                    </span>
                    <StatusBadge status={inc.severity} size="xs" />
                  </div>
                  <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-muted">
                    <span>{inc.model_slug}</span>
                    <span>
                      ×{inc.occurrence_count} • {formatRelativeTime(inc.created_at)}
                    </span>
                  </div>
                </Link>
              ))
            )}
          </div>
        </Panel>

        {/* Recent Monitoring Runs */}
        <Panel>
          <PanelHeader
            title="Monitoring Activity"
            subtitle="Completed evaluation jobs & triggers"
          />
          <div className="divide-y divide-border max-h-72 overflow-y-auto">
            {recent_activity.slice(0, 7).map((r) => (
              <Link
                key={r.id}
                to={`/models/${r.model_slug}`}
                className="flex items-center justify-between px-4 py-2.5 hover:bg-elevated/50 transition-colors"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <Clock className="h-3.5 w-3.5 text-muted shrink-0" />
                    <span className="text-xs font-medium text-foreground truncate">
                      {r.model_name}
                    </span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] text-muted">
                    {r.trigger_type} • n={r.sample_size} ({r.labeled_count} labeled)
                  </div>
                </div>
                <div className="text-right shrink-0">
                  <StatusBadge status={r.overall_health} size="xs" />
                  <div className="mt-0.5 font-mono text-[10px] text-muted">
                    {r.duration_ms ? `${Math.round(r.duration_ms)}ms` : "—"} •{" "}
                    {formatRelativeTime(r.completed_at || r.started_at)}
                  </div>
                </div>
              </Link>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}
