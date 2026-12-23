import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { FlaskConical, Loader2, Play, RotateCcw } from "lucide-react";
import { api } from "@/services/api";
import { Button, StatusBadge } from "@/components/ui/primitives";

const DEMO_MODELS = [
  { slug: "customer-churn", label: "Customer Churn" },
  { slug: "loan-default-risk", label: "Loan Default Risk" },
  { slug: "energy-consumption", label: "Energy Consumption" },
];

const SCENARIOS = [
  { id: "healthy", label: "Healthy traffic" },
  { id: "gradual_drift", label: "Gradual drift" },
  { id: "sudden_drift", label: "Sudden drift" },
  { id: "prediction_drift", label: "Prediction shift" },
  { id: "performance_degradation", label: "Performance drop" },
  { id: "schema_errors", label: "Schema errors" },
  { id: "latency_spike", label: "Latency spike" },
];

export function SimulatorBar({ defaultModelSlug }: { defaultModelSlug?: string }) {
  const qc = useQueryClient();
  const [modelSlug, setModelSlug] = useState(defaultModelSlug || "customer-churn");
  const [scenario, setScenario] = useState("sudden_drift");
  const [includeGt, setIncludeGt] = useState(true);
  const [lastResult, setLastResult] = useState<any>(null);

  const invalidateAll = () => {
    qc.invalidateQueries({ queryKey: ["overview"] });
    qc.invalidateQueries({ queryKey: ["models"] });
    qc.invalidateQueries({ queryKey: ["model"] });
    qc.invalidateQueries({ queryKey: ["monitoring-latest"] });
    qc.invalidateQueries({ queryKey: ["monitoring-history"] });
    qc.invalidateQueries({ queryKey: ["drift-explorer"] });
    qc.invalidateQueries({ queryKey: ["incidents"] });
    qc.invalidateQueries({ queryKey: ["predictions"] });
    qc.invalidateQueries({ queryKey: ["compare"] });
  };

  const runMut = useMutation({
    mutationFn: () =>
      api.runScenario({
        model_slug: modelSlug,
        scenario,
        count: 100,
        include_ground_truth: includeGt,
      }),
    onSuccess: (res) => {
      setLastResult(res);
      invalidateAll();
    },
  });

  const resetMut = useMutation({
    mutationFn: api.resetDemo,
    onSuccess: () => {
      setLastResult({ reset: true });
      invalidateAll();
    },
  });

  return (
    <div className="rounded-lg border border-border bg-elevated/45 px-4 py-3">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <FlaskConical className="h-4 w-4 shrink-0 text-muted" />
          <div className="min-w-0">
            <span className="text-[13px] font-medium text-foreground">
              Simulate production traffic
            </span>
            <span className="hidden sm:inline text-xs text-muted ml-2">
              — runs synthetic batches through the real drift and alerting pipeline
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select demo model"
            value={modelSlug}
            onChange={(e) => setModelSlug(e.target.value)}
            className="h-8 rounded-md border border-border-strong bg-surface px-2.5 text-xs text-foreground"
          >
            {DEMO_MODELS.map((m) => (
              <option key={m.slug} value={m.slug}>
                {m.label}
              </option>
            ))}
          </select>

          <select
            aria-label="Select simulation scenario"
            value={scenario}
            onChange={(e) => setScenario(e.target.value)}
            className="h-8 rounded-md border border-border-strong bg-surface px-2.5 text-xs text-foreground"
          >
            {SCENARIOS.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>

          <label className="flex items-center gap-1.5 text-xs text-muted cursor-pointer select-none px-1.5">
            <input
              type="checkbox"
              checked={includeGt}
              onChange={(e) => setIncludeGt(e.target.checked)}
              className="rounded border-border-strong accent-[rgb(var(--mw-accent))]"
            />
            With labels
          </label>

          <Button
            variant="primary"
            onClick={() => runMut.mutate()}
            disabled={runMut.isPending || resetMut.isPending}
          >
            {runMut.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            Run Scenario
          </Button>

          <Button
            variant="ghost"
            onClick={() => resetMut.mutate()}
            disabled={runMut.isPending || resetMut.isPending}
            title="Restore initial demo state"
          >
            {resetMut.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RotateCcw className="h-3.5 w-3.5" />
            )}
            Reset
          </Button>
        </div>
      </div>

      {lastResult && (
        <div className="mt-2.5 flex flex-wrap items-center gap-2.5 border-t border-border/70 pt-2.5 text-xs">
          {lastResult.reset ? (
            <span className="text-emerald-400">
              Demo state restored to clean baselines and initial windows.
            </span>
          ) : (
            <>
              <span className="text-muted">
                Sent <strong className="font-mono text-foreground">{lastResult.events_ingested}</strong>{" "}
                events ({lastResult.ground_truth_matched} labeled) to{" "}
                <span className="font-mono text-foreground">{lastResult.model_slug}</span>
              </span>
              <StatusBadge status={lastResult.overall_health} size="xs" />
              {lastResult.summary?.max_feature_psi !== undefined &&
                lastResult.summary?.max_feature_psi !== null && (
                  <span className="font-mono text-[11px] text-muted">
                    peak PSI {Number(lastResult.summary.max_feature_psi).toFixed(3)}
                  </span>
                )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
