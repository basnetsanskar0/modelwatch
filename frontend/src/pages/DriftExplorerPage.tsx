import { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Waves, Info } from "lucide-react";
import { api } from "@/services/api";
import type { FeatureDriftItem } from "@/types/api";
import { Panel, PanelHeader, StatusBadge } from "@/components/ui/primitives";
import { DistributionComparisonChart } from "@/components/charts/DistributionComparisonChart";
import { formatMetric } from "@/lib/utils";

export function DriftExplorerPage() {
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [selectedFeature, setSelectedFeature] = useState<FeatureDriftItem | null>(null);

  const { data: models = [] } = useQuery({
    queryKey: ["models"],
    queryFn: () => api.listModels(),
  });

  const { data, isLoading } = useQuery({
    queryKey: ["drift-explorer", selectedModel],
    queryFn: () => api.getDriftExplorer(selectedModel || undefined),
  });

  const features = data?.features || [];

  useEffect(() => {
    if (features.length > 0 && (!selectedFeature || !features.some((f) => f.feature_name === selectedFeature.feature_name && f.model_slug === selectedFeature.model_slug))) {
      setSelectedFeature(features[0]);
    }
  }, [features, selectedFeature]);

  const heatColor = (psi: number | null, status: string) => {
    if (status === "insufficient_data" || psi === null) return "bg-elevated border-border text-muted";
    if (status === "critical" || psi >= 0.25) return "bg-rose-500/20 border-rose-500/40 text-rose-300";
    if (status === "warning" || psi >= 0.10) return "bg-amber-500/20 border-amber-500/40 text-amber-300";
    return "bg-emerald-500/12 border-emerald-500/30 text-emerald-300";
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Drift Explorer</h1>
          <p className="text-xs text-muted mt-0.5">
            Feature-level statistical drift heatmap with FDR-adjusted p-values, PSI, Jensen–Shannon, and Wasserstein diagnostics.
          </p>
        </div>
        <select
          value={selectedModel}
          onChange={(e) => setSelectedModel(e.target.value)}
          className="h-8 rounded-md border border-border-strong bg-elevated px-3 text-xs text-foreground"
        >
          <option value="">All Registered Models</option>
          {models.map((m) => (
            <option key={m.slug} value={m.slug}>
              {m.name} ({m.slug})
            </option>
          ))}
        </select>
      </div>

      {/* Interactive Feature Drift Heatmap */}
      <Panel>
        <PanelHeader
          title="Feature Drift Heatmap"
          subtitle="Click any feature cell to inspect overlaid baseline vs. production distributions and test statistics"
        />
        <div className="p-4">
          {isLoading ? (
            <div className="text-xs text-muted py-6 text-center">Computing drift matrix...</div>
          ) : features.length === 0 ? (
            <div className="text-xs text-muted py-6 text-center">
              No feature drift evaluations found yet.
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-2.5">
              {features.map((f) => {
                const isSelected =
                  selectedFeature?.feature_name === f.feature_name &&
                  selectedFeature?.model_slug === f.model_slug;
                return (
                  <button
                    key={`${f.model_slug}-${f.feature_name}`}
                    onClick={() => setSelectedFeature(f)}
                    className={`rounded-md border p-2.5 text-left transition-all ${heatColor(
                      f.psi,
                      f.status
                    )} ${isSelected ? "ring-2 ring-accent ring-offset-1 ring-offset-canvas" : "hover:brightness-110"}`}
                  >
                    <div className="font-mono text-[10px] opacity-75 truncate">
                      {f.model_slug}
                    </div>
                    <div className="mt-0.5 font-mono text-xs font-semibold truncate text-foreground">
                      {f.feature_name}
                    </div>
                    <div className="mt-2 flex items-baseline justify-between font-mono text-[11px]">
                      <span>PSI {formatMetric(f.psi, 3)}</span>
                      <span className="text-[10px] opacity-80">{f.feature_type.slice(0, 3)}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </Panel>

      {/* Selected Feature Deep-Dive */}
      {selectedFeature && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <Panel className="lg:col-span-2">
            <PanelHeader
              title={
                <span className="flex items-center gap-2 font-mono">
                  <Waves className="h-4 w-4 text-accent" />
                  {selectedFeature.feature_name}
                  <span className="text-xs font-normal text-muted">
                    ({selectedFeature.model_name})
                  </span>
                </span>
              }
              subtitle="Baseline reference (indigo) vs. Production window (amber)"
              action={<StatusBadge status={selectedFeature.status} />}
            />
            <div className="p-4">
              <DistributionComparisonChart
                baselineDist={selectedFeature.baseline_dist}
                currentDist={selectedFeature.current_dist}
                height={260}
              />
              <div className="mt-3 rounded-md border border-border bg-elevated/60 p-3 text-xs text-muted flex gap-2">
                <Info className="h-4 w-4 text-accent shrink-0 mt-0.5" />
                <span>{selectedFeature.explanation}</span>
              </div>
            </div>
          </Panel>

          <Panel>
            <PanelHeader
              title="Statistical Breakdown"
              subtitle={`Method: ${selectedFeature.method}`}
            />
            <div className="p-4 space-y-2.5 font-mono text-xs">
              <StatRow label="Feature Type" value={selectedFeature.feature_type} />
              <StatRow label="PSI (Effect Size)" value={formatMetric(selectedFeature.psi, 4)} />
              <StatRow label="Threshold (Warn)" value={formatMetric(selectedFeature.threshold, 3)} />
              <StatRow label="Jensen–Shannon" value={formatMetric(selectedFeature.js_divergence, 4)} />
              {selectedFeature.wasserstein !== null && (
                <StatRow label="Wasserstein (Norm)" value={formatMetric(selectedFeature.wasserstein, 4)} />
              )}
              <StatRow label="Raw p-value" value={formatMetric(selectedFeature.p_value, 5)} />
              <StatRow label="FDR Adj. p-value" value={formatMetric(selectedFeature.adjusted_p_value, 5)} />
              <StatRow label="Sample Size (Prod)" value={String(selectedFeature.sample_size)} />
              <StatRow label="Sample Size (Base)" value={String(selectedFeature.baseline_sample_size)} />
              <div className="pt-2 border-t border-border space-y-1.5">
                <StatRow
                  label="Stat. Significant"
                  value={selectedFeature.statistically_significant ? "YES (adj p < α)" : "NO"}
                />
                <StatRow
                  label="Practical Shift"
                  value={selectedFeature.practically_significant ? "YES" : "NO"}
                />
              </div>
            </div>
          </Panel>
        </div>
      )}
    </div>
  );
}

function StatRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between py-1 border-b border-border/60 last:border-0">
      <span className="text-muted font-sans">{label}</span>
      <span className="text-foreground tabular-nums">{value}</span>
    </div>
  );
}
