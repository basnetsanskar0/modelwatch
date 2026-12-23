import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, CheckCircle2, ChevronRight } from "lucide-react";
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
import { api, IS_BROWSER_SANDBOX } from "@/services/api";
import { Panel, PanelHeader, Skeleton, StatusBadge } from "@/components/ui/primitives";
import { SimulatorBar } from "@/features/simulator/SimulatorBar";
import { formatMetric, formatRelativeTime } from "@/lib/utils";

const TOOLTIP_STYLE = {
  backgroundColor: "rgb(var(--mw-surface))",
  border: "1px solid rgb(var(--mw-border-strong))",
  borderRadius: "8px",
  fontSize: "11.5px",
  color: "rgb(var(--mw-fg))",
};

function buildEditorialHeadline(
  models: Array<{ name: string; health: string; summary?: Record<string, any> }>
): { title: string; subtitle: string } {
  const critical = models.filter((m) => m.health === "critical");
  const warning = models.filter((m) => m.health === "warning");
  const healthy = models.filter((m) => m.health === "healthy");

  if (critical.length === 0 && warning.length === 0) {
    return {
      title: `All ${models.length} models are running steadily.`,
      subtitle: "Input distributions, verified metrics, and serving latency sit within baseline thresholds.",
    };
  }

  const worst = [...critical, ...warning].sort(
    (a, b) => (b.summary?.max_feature_psi ?? 0) - (a.summary?.max_feature_psi ?? 0)
  )[0];
  const worstPsi = worst?.summary?.max_feature_psi;

  if (critical.length > 0) {
    const noun = critical.length === 1 ? "model needs" : "models need";
    return {
      title: `${critical.length} ${noun} attention right now.`,
      subtitle: worst
        ? `${worst.name} shows the largest shift${worstPsi != null ? ` (peak PSI ${Number(worstPsi).toFixed(2)})` : ""}${healthy.length > 0 ? `, while ${healthy.length} other ${healthy.length === 1 ? "model remains" : "models remain"} healthy.` : "."}`
        : "Review active drift and incident evidence below.",
    };
  }

  return {
    title: `${warning.length} ${warning.length === 1 ? "model shows" : "models show"} early drift.`,
    subtitle: worst
      ? `Keep an eye on ${worst.name}${worstPsi != null ? ` (PSI ${Number(worstPsi).toFixed(2)})` : ""} before deciding whether retraining is warranted.`
      : "No critical alerts are open.",
  };
}

export function OverviewPage() {
  const { data, isLoading, error } = useQuery({
    queryKey: ["overview"],
    queryFn: api.getOverview,
  });

  if (isLoading) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-14 w-96" />
        <Skeleton className="h-12 w-full" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }

  if (error || !data) {
    return (
      <Panel className="p-6 text-center">
        <p className="text-sm text-rose-400">
          Couldn’t reach the ModelWatch API: {(error as Error)?.message}
        </p>
      </Panel>
    );
  }

  const { kpis, models, recent_drift_events, active_alerts, recent_activity, volume_series } = data;
  const brief = buildEditorialHeadline(models);
  const todayStr = new Date().toLocaleDateString(undefined, {
    weekday: "long",
    month: "short",
    day: "numeric",
  });

  return (
    <div className="space-y-7">
      {/* Human editorial briefing header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-6 border-b border-border">
        <div>
          <div className="flex items-center gap-2 text-xs text-muted mb-2">
            <span>{todayStr}</span>
            <span className="opacity-40">·</span>
            <span>{IS_BROWSER_SANDBOX ? "Interactive sandbox" : "Production workspace"}</span>
          </div>
          <h1>{brief.title}</h1>
          <p className="text-muted">{brief.subtitle}</p>
        </div>

        {/* Flat, quiet figure strip — replaces 4 generic boxed KPI cards */}
        <div className="flex flex-wrap items-center gap-x-7 gap-y-3 shrink-0">
          <StatItem label="Models" value={kpis.registered_models} detail={`${kpis.healthy_models} steady`} />
          <StatItem
            label="Flagged"
            value={kpis.models_with_issues}
            tone={kpis.models_with_issues > 0 ? "warn" : "good"}
          />
          <StatItem
            label="Predictions"
            value={kpis.total_predictions.toLocaleString()}
            detail={`${kpis.predictions_24h.toLocaleString()} / 24h`}
          />
          <StatItem
            label="Open alerts"
            value={kpis.open_incidents}
            tone={kpis.critical_incidents > 0 ? "bad" : kpis.open_incidents > 0 ? "warn" : "good"}
            detail={kpis.critical_incidents > 0 ? `${kpis.critical_incidents} critical` : "none critical"}
          />
        </div>
      </div>

      {/* Main asymmetric layout: 8 cols models + telemetry / 4 cols attention queue */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div className="xl:col-span-8 space-y-6">
          {/* Models Roster */}
          <section className="space-y-2.5">
            <div className="flex items-baseline justify-between px-0.5">
              <h2 className="text-[13px] font-medium text-foreground">Monitored models</h2>
              <div className="flex items-center gap-4 text-xs">
                <Link to="/compare" className="text-muted hover:text-foreground transition-colors">
                  Compare versions
                </Link>
                <Link
                  to="/models"
                  className="inline-flex items-center gap-1 text-accent hover:underline"
                >
                  Registry <ArrowRight className="h-3 w-3" />
                </Link>
              </div>
            </div>

            <Panel className="overflow-hidden">
              <div className="hidden sm:grid sm:grid-cols-12 gap-3 border-b border-border/70 px-4 py-2 text-[11px] text-muted">
                <span className="col-span-5">Model</span>
                <span className="col-span-2 text-right">Peak PSI</span>
                <span className="col-span-2 text-right">Verified</span>
                <span className="col-span-2 text-right">Drift trend</span>
                <span className="col-span-1 text-right" />
              </div>

              <div className="divide-y divide-border/70">
                {models.map((m) => {
                  const perfMetrics = m.summary?.performance_metrics || {};
                  const perfAvailable =
                    m.summary?.performance_status && m.summary.performance_status !== "unavailable";
                  const perfText = perfAvailable
                    ? m.model_type === "regression"
                      ? `R² ${formatMetric(perfMetrics.r2, 2)}`
                      : `F1 ${formatMetric(perfMetrics.f1, 2)}`
                    : "Unlabeled";
                  const strokeColor =
                    m.health === "critical"
                      ? "#FF7A6B"
                      : m.health === "warning"
                      ? "#F2B84B"
                      : "#5EE0A8";

                  return (
                    <Link
                      key={m.id}
                      to={`/models/${m.slug}`}
                      className="group grid grid-cols-1 sm:grid-cols-12 items-center gap-3 px-4 py-3.5 hover:bg-elevated/45 transition-colors"
                    >
                      <div className="sm:col-span-5 min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-[13.5px] font-medium text-foreground group-hover:text-accent transition-colors truncate">
                            {m.name}
                          </span>
                          <StatusBadge status={m.health} size="xs" />
                        </div>
                        <div className="mt-1 flex items-center gap-2 text-[11.5px] text-muted">
                          <span className="font-mono">v{m.active_version || "1.0.0"}</span>
                          <span className="opacity-40">·</span>
                          <span>{m.owner}</span>
                          <span className="opacity-40">·</span>
                          <span className="tabular-nums">
                            {m.prediction_count.toLocaleString()} preds
                          </span>
                        </div>
                      </div>

                      <div className="sm:col-span-2 sm:text-right font-mono text-xs tabular-nums">
                        <span className="sm:hidden text-muted font-sans mr-1.5">Peak PSI:</span>
                        <span className="text-foreground">
                          {formatMetric(m.summary?.max_feature_psi, 3)}
                        </span>
                      </div>

                      <div className="sm:col-span-2 sm:text-right font-mono text-xs tabular-nums">
                        <span className="sm:hidden text-muted font-sans mr-1.5">Verified:</span>
                        <span className={perfAvailable ? "text-foreground" : "text-muted"}>
                          {perfText}
                        </span>
                        {m.summary?.serving_latency_p95_ms != null && (
                          <div className="text-[10.5px] text-muted">
                            {Math.round(m.summary.serving_latency_p95_ms)}ms p95
                          </div>
                        )}
                      </div>

                      <div className="sm:col-span-2 flex sm:justify-end">
                        {m.sparkline && m.sparkline.length > 1 ? (
                          <div className="h-7 w-20">
                            <ResponsiveContainer width="100%" height="100%">
                              <LineChart data={m.sparkline}>
                                <Line
                                  type="monotone"
                                  dataKey="max_psi"
                                  stroke={strokeColor}
                                  strokeWidth={1.75}
                                  dot={false}
                                />
                              </LineChart>
                            </ResponsiveContainer>
                          </div>
                        ) : (
                          <span className="text-[11px] text-muted">—</span>
                        )}
                      </div>

                      <div className="hidden sm:flex sm:col-span-1 justify-end text-muted/50 group-hover:text-foreground transition-colors">
                        <ChevronRight className="h-4 w-4" />
                      </div>
                    </Link>
                  );
                })}
              </div>
            </Panel>
          </section>

          {/* Traffic chart + Drift shifts side by side */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <Panel>
              <PanelHeader
                title="Prediction volume"
                subtitle="Hourly events logged across all models"
              />
              <div className="p-4 h-56">
                {volume_series.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={volume_series} margin={{ top: 8, right: 6, left: -22, bottom: 0 }}>
                      <defs>
                        <linearGradient id="mwVol" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#9B8AFB" stopOpacity={0.28} />
                          <stop offset="100%" stopColor="#9B8AFB" stopOpacity={0.0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="2 4" stroke="rgba(152,145,134,0.16)" vertical={false} />
                      <XAxis dataKey="bucket" tick={{ fontSize: 10, fill: "#989186" }} tickLine={false} axisLine={false} />
                      <YAxis tick={{ fontSize: 10, fill: "#989186" }} tickLine={false} axisLine={false} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Area
                        type="monotone"
                        dataKey="volume"
                        name="Predictions"
                        stroke="#9B8AFB"
                        strokeWidth={1.8}
                        fill="url(#mwVol)"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full items-center justify-center text-xs text-muted">
                    No events logged in the recent window.
                  </div>
                )}
              </div>
            </Panel>

            <Panel>
              <PanelHeader
                title="Shifted features"
                subtitle="Inputs that moved past practical thresholds"
                action={
                  <Link to="/drift" className="text-xs text-accent hover:underline">
                    Explore
                  </Link>
                }
              />
              <div className="divide-y divide-border/70 max-h-56 overflow-y-auto">
                {recent_drift_events.length === 0 ? (
                  <div className="p-8 text-center text-xs text-muted flex flex-col items-center gap-2">
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    No features are drifting right now.
                  </div>
                ) : (
                  recent_drift_events.slice(0, 6).map((d) => (
                    <Link
                      key={d.id}
                      to={`/models/${d.model_slug}`}
                      className="flex items-center justify-between gap-3 px-4 py-2.5 hover:bg-elevated/45 transition-colors"
                    >
                      <div className="min-w-0">
                        <div className="font-mono text-xs text-foreground truncate">
                          {d.feature_name}
                        </div>
                        <div className="text-[11px] text-muted truncate">
                          {d.model_name} · n={d.sample_size}
                        </div>
                      </div>
                      <div className="flex items-center gap-2.5 shrink-0">
                        <span className="font-mono text-xs tabular-nums text-foreground">
                          {formatMetric(d.psi, 3)}
                        </span>
                        <StatusBadge status={d.status} size="xs" />
                      </div>
                    </Link>
                  ))
                )}
              </div>
            </Panel>
          </div>
        </div>

        {/* Right column: Attention queue + Evaluation log */}
        <div className="xl:col-span-4 space-y-5">
          <Panel>
            <PanelHeader
              title="Open incidents"
              subtitle="Grouped by condition, deduplicated across runs"
              action={
                <Link to="/incidents" className="text-xs text-accent hover:underline">
                  All ({kpis.open_incidents})
                </Link>
              }
            />
            <div className="divide-y divide-border/70 max-h-[300px] overflow-y-auto">
              {active_alerts.length === 0 ? (
                <div className="p-8 text-center text-xs text-muted flex flex-col items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  All clear — no open alerts.
                </div>
              ) : (
                active_alerts.slice(0, 6).map((inc) => (
                  <Link
                    key={inc.id}
                    to="/incidents"
                    className="block px-4 py-3 hover:bg-elevated/45 transition-colors"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="text-[12.5px] font-medium text-foreground leading-snug">
                        {inc.title}
                      </span>
                      <StatusBadge status={inc.severity} size="xs" />
                    </div>
                    <div className="mt-1.5 flex items-center justify-between text-[11px] text-muted">
                      <span className="font-mono">{inc.model_slug}</span>
                      <span className="tabular-nums">
                        {inc.occurrence_count > 1 ? `${inc.occurrence_count}× · ` : ""}
                        {formatRelativeTime(inc.created_at)}
                      </span>
                    </div>
                  </Link>
                ))
              )}
            </div>
          </Panel>

          <Panel>
            <PanelHeader title="Recent evaluations" subtitle="Latest monitoring passes" />
            <div className="divide-y divide-border/70 max-h-[250px] overflow-y-auto">
              {recent_activity.slice(0, 6).map((r) => (
                <Link
                  key={r.id}
                  to={`/models/${r.model_slug}`}
                  className="flex items-center justify-between gap-2 px-4 py-2.5 hover:bg-elevated/45 transition-colors"
                >
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-foreground truncate">
                      {r.model_name}
                    </div>
                    <div className="text-[11px] text-muted tabular-nums">
                      {r.sample_size} events · {r.labeled_count} labeled
                    </div>
                  </div>
                  <div className="text-right shrink-0">
                    <StatusBadge status={r.overall_health} size="xs" />
                    <div className="mt-0.5 text-[10.5px] text-muted tabular-nums">
                      {formatRelativeTime(r.completed_at || r.started_at)}
                    </div>
                  </div>
                </Link>
              ))}
            </div>
          </Panel>
        </div>
      </div>

      {/* Interactive Demo Traffic Bar placed cleanly below primary telemetry so data leads first */}
      <SimulatorBar />
    </div>
  );
}

function StatItem({
  label,
  value,
  detail,
  tone,
}: {
  label: string;
  value: React.ReactNode;
  detail?: string;
  tone?: "good" | "warn" | "bad";
}) {
  const dot =
    tone === "good"
      ? "bg-emerald-400"
      : tone === "warn"
      ? "bg-amber-400"
      : tone === "bad"
      ? "bg-rose-400"
      : null;

  return (
    <div>
      <div className="flex items-center gap-1.5 text-[11.5px] text-muted">
        {dot && <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />}
        {label}
      </div>
      <div className="mt-0.5 text-xl font-semibold tracking-tight tabular-nums text-foreground">
        {value}
      </div>
      {detail && <div className="text-[11px] text-muted">{detail}</div>}
    </div>
  );
}
