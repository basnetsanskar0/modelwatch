import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Play, RotateCcw, Sparkles, Loader2 } from "lucide-react";
import { api } from "@/services/api";
import { Button, Panel, StatusBadge } from "@/components/ui/primitives";

const DEMO_MODELS = [
  { slug: "customer-churn", label: "Customer Churn (Classifier)" },
  { slug: "loan-default-risk", label: "Loan Default Risk (Synthetic Classifier)" },
  { slug: "energy-consumption", label: "Energy Consumption (Regressor)" },
];

const SCENARIOS = [
  { id: "healthy", label: "Healthy Traffic" },
  { id: "gradual_drift", label: "Gradual Data Drift" },
  { id: "sudden_drift", label: "Sudden Data Drift" },
  { id: "prediction_drift", label: "Prediction Shift" },
  { id: "performance_degradation", label: "Performance Degradation" },
  { id: "schema_errors", label: "Schema Errors" },
  { id: "latency_spike", label: "Latency Spike" },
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
    <Panel className="p-3.5 border-accent/30 bg-surface">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex items-start sm:items-center gap-2.5">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-accent/15 text-accent border border-accent/30">
            <Sparkles className="h-3.5 w-3.5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-foreground">
                Live Demo Traffic Simulator
              </span>
              <span className="rounded bg-elevated px-1.5 py-0.5 font-mono text-[10px] text-muted border border-border">
                SYNTHETIC • REAL PIPELINE
              </span>
            </div>
            <p className="text-[11px] text-muted">
              Stream real scikit-learn predictions through the ingestion, statistical drift, alerting, and recommendation pipeline.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select demo model"
            value={modelSlug}
            onChange={(e) => setModelSlug(e.target.value)}
            className="h-8 rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground focus:outline-none focus:border-accent"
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
            className="h-8 rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground focus:outline-none focus:border-accent"
          >
            {SCENARIOS.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>

          <label className="flex items-center gap-1.5 text-[11px] text-muted cursor-pointer select-none px-1">
            <input
              type="checkbox"
              checked={includeGt}
              onChange={(e) => setIncludeGt(e.target.checked)}
              className="rounded border-border-strong accent-indigo-500"
            />
            Labels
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
            variant="secondary"
            onClick={() => resetMut.mutate()}
            disabled={runMut.isPending || resetMut.isPending}
            title="Restore clean reproducible demo environment"
          >
            {resetMut.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RotateCcw className="h-3.5 w-3.5" />
            )}
            Reset Demo
          </Button>
        </div>
      </div>

      {lastResult && (
        <div className="mt-2.5 flex flex-wrap items-center gap-3 border-t border-border pt-2.5 text-xs">
          {lastResult.reset ? (
            <span className="text-emerald-400 font-mono">
              Demo environment restored with deterministic baselines and 3 trained models.
            </span>
          ) : (
            <>
              <span className="font-mono text-muted">
                Ingested <strong className="text-foreground">{lastResult.events_ingested}</strong> events
                ({lastResult.ground_truth_matched} labeled) into{" "}
                <strong className="text-foreground">{lastResult.model_slug}</strong> [{lastResult.scenario}]
              </span>
              <StatusBadge status={lastResult.overall_health} size="xs" />
              {lastResult.summary?.max_feature_psi !== undefined &&
                lastResult.summary?.max_feature_psi !== null && (
                  <span className="font-mono text-[11px] text-muted">
                    max PSI={Number(lastResult.summary.max_feature_psi).toFixed(3)}
                  </span>
                )}
            </>
          )}
        </div>
      )}
    </Panel>
  );
}
