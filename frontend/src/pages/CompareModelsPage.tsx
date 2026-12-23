import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { GitCompareArrows, Info } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/services/api";
import { Panel, PanelHeader, StatusBadge } from "@/components/ui/primitives";
import { formatMetric, formatPercent } from "@/lib/utils";

export function CompareModelsPage() {
  const { data: models = [] } = useQuery({
    queryKey: ["models"],
    queryFn: () => api.listModels(),
  });

  const [primarySlug, setPrimarySlug] = useState("customer-churn");
  const [secondarySlug, setSecondarySlug] = useState("");

  const primaryModel = models.find((m) => m.slug === primarySlug);
  const compatibleModels = models.filter(
    (m) => m.slug !== primarySlug && (!primaryModel || m.model_type === primaryModel.model_type)
  );

  const { data, isLoading, error } = useQuery({
    queryKey: ["compare", primarySlug, secondarySlug],
    queryFn: () => api.compareModels(primarySlug, secondarySlug || undefined),
    enabled: Boolean(primarySlug),
  });

  const versions: any[] = data?.versions || [];

  // Build side-by-side PSI chart across shared features
  const allFeatures = Array.from(
    new Set(versions.flatMap((v) => Object.keys(v.drift_summary?.feature_psi || {})))
  );
  const psiChartData = allFeatures.map((feat) => {
    const row: Record<string, any> = { feature: feat };
    versions.forEach((v) => {
      const label = `${v.model_slug}@v${v.version}`;
      row[label] = Number((v.drift_summary?.feature_psi?.[feat] ?? 0).toFixed(4));
    });
    return row;
  });

  const barColors = ["#6366F1", "#10B981", "#F59E0B", "#38BDF8"];

  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight flex items-center gap-2">
            <GitCompareArrows className="h-5 w-5 text-accent" />
            Model Version Comparison
          </h1>
          <p className="text-xs text-muted mt-0.5">
            Side-by-side comparison of MLflow-tracked versions or compatible models across training, production performance, drift, and latency.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={primarySlug}
            onChange={(e) => {
              setPrimarySlug(e.target.value);
              setSecondarySlug("");
            }}
            className="h-8 rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
          >
            {models.map((m) => (
              <option key={m.slug} value={m.slug}>
                {m.name} ({m.versions.length} ver)
              </option>
            ))}
          </select>

          <span className="text-xs text-muted">vs.</span>

          <select
            value={secondarySlug}
            onChange={(e) => setSecondarySlug(e.target.value)}
            className="h-8 rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
          >
            <option value="">Compare versions of selected model</option>
            {compatibleModels.map((m) => (
              <option key={m.slug} value={m.slug}>
                {m.name} (compatible {m.model_type.replace("_", " ")})
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Anti-recency-bias principle banner */}
      <div className="rounded-lg border border-border bg-surface px-4 py-2.5 text-xs text-muted flex items-center gap-2">
        <Info className="h-4 w-4 text-accent shrink-0" />
        <span>
          {data?.note ||
            "Comparing compatible tasks only. Newer deployment dates do not imply superior reliability—evaluate verified ground-truth metrics, drift exposure, and serving latency together."}
        </span>
      </div>

      {isLoading ? (
        <Panel className="p-8 text-center text-xs text-muted">Loading version comparison...</Panel>
      ) : error ? (
        <Panel className="p-6 text-center text-xs text-rose-400">
          {(error as Error).message}
        </Panel>
      ) : (
        <>
          {/* Comparison Table */}
          <Panel className="overflow-x-auto">
            <PanelHeader
              title="Side-by-Side Metrics & MLflow Metadata"
              subtitle={`Task type: ${(data?.task_type || "").replace("_", " ")}`}
            />
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-border bg-elevated/40 text-[10px] uppercase tracking-wider text-muted">
                  <th className="px-3 py-2.5">Model / Version</th>
                  <th className="px-3 py-2.5">Health</th>
                  <th className="px-3 py-2.5">Deployed</th>
                  <th className="px-3 py-2.5">MLflow Run</th>
                  <th className="px-3 py-2.5">Baseline (Val)</th>
                  <th className="px-3 py-2.5">Prod Perf</th>
                  <th className="px-3 py-2.5">GT Cov</th>
                  <th className="px-3 py-2.5">Max PSI</th>
                  <th className="px-3 py-2.5">P95</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border font-mono">
                {versions.map((v) => {
                  const baseMetrics = v.baseline_training_metrics || {};
                  const prodMetrics = v.production_performance?.metrics || {};
                  const keyMetric = data?.task_type === "regression" ? "r2" : "f1";
                  return (
                    <tr key={v.version_id} className="hover:bg-elevated/40">
                      <td className="px-3 py-2.5 font-sans">
                        <div className="font-semibold text-foreground">
                          {v.model_name}{" "}
                          <span className="font-mono text-accent">v{v.version}</span>
                        </div>
                        <div className="text-[11px] text-muted">
                          {v.is_active ? "Active Production" : v.status} •{" "}
                          {v.production_predictions} preds
                        </div>
                      </td>
                      <td className="px-3 py-2.5">
                        <StatusBadge status={v.overall_health} size="xs" />
                      </td>
                      <td className="px-3 py-2.5 text-muted">
                        {new Date(v.deployed_at).toLocaleDateString()}
                      </td>
                      <td className="px-3 py-2.5 text-[11px] text-muted">
                        {v.mlflow_run_id ? v.mlflow_run_id.slice(0, 10) : "—"}
                      </td>
                      <td className="px-3 py-2.5 text-foreground">
                        {keyMetric.toUpperCase()} {formatMetric(baseMetrics[keyMetric], 3)}
                      </td>
                      <td className="px-3 py-2.5 text-foreground">
                        {v.production_performance?.status === "unavailable"
                          ? "Unavailable"
                          : `${keyMetric.toUpperCase()} ${formatMetric(prodMetrics[keyMetric], 3)}`}
                      </td>
                      <td className="px-3 py-2.5 text-muted">
                        {formatPercent(v.production_performance?.ground_truth_coverage)}
                      </td>
                      <td className="px-3 py-2.5 text-foreground">
                        {formatMetric(v.drift_summary?.max_psi, 3)}
                      </td>
                      <td className="px-3 py-2.5 text-muted">
                        {v.operational?.serving_p95_ms != null
                          ? `${v.operational.serving_p95_ms} ms`
                          : "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </Panel>

          {/* Feature Drift PSI Comparison Chart */}
          {psiChartData.length > 0 && (
            <Panel>
              <PanelHeader
                title="Feature Drift PSI Comparison"
                subtitle="Compares per-feature Population Stability Index across versions"
              />
              <div className="p-4 h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={psiChartData} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" vertical={false} />
                    <XAxis dataKey="feature" tick={{ fontSize: 11, fill: "#8A94A8" }} />
                    <YAxis tick={{ fontSize: 11, fill: "#8A94A8" }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#101218",
                        border: "1px solid #2A3040",
                        borderRadius: "8px",
                        fontSize: "11px",
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: "11px" }} />
                    {versions.map((v, idx) => {
                      const key = `${v.model_slug}@v${v.version}`;
                      return (
                        <Bar
                          key={key}
                          dataKey={key}
                          fill={barColors[idx % barColors.length]}
                          radius={[3, 3, 0, 0]}
                        />
                      );
                    })}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          )}
        </>
      )}
    </div>
  );
}
