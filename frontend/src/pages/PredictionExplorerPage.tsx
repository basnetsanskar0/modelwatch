import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Search, Sparkles, X } from "lucide-react";
import { api } from "@/services/api";
import type { PredictionEventItem } from "@/types/api";
import { Button, Panel, StatusBadge } from "@/components/ui/primitives";
import { formatMetric, formatRelativeTime } from "@/lib/utils";

export function PredictionExplorerPage() {
  const qc = useQueryClient();
  const [modelFilter, setModelFilter] = useState("");
  const [search, setSearch] = useState("");
  const [schemaOnly, setSchemaOnly] = useState(false);
  const [labeledOnly, setLabeledOnly] = useState(false);
  const [page, setPage] = useState(1);
  const [selected, setSelected] = useState<PredictionEventItem | null>(null);
  const [gtInput, setGtInput] = useState("");

  const { data: models = [] } = useQuery({
    queryKey: ["models"],
    queryFn: () => api.listModels(),
  });

  const { data, isLoading } = useQuery({
    queryKey: ["predictions", modelFilter, search, schemaOnly, labeledOnly, page],
    queryFn: () =>
      api.listPredictions({
        model_id: modelFilter || undefined,
        search: search || undefined,
        schema_errors_only: schemaOnly,
        labeled_only: labeledOnly,
        page,
        page_size: 20,
      }),
  });

  const { data: localExplain, isLoading: explainLoading } = useQuery({
    queryKey: ["local-explain", selected?.id],
    queryFn: () => api.getLocalExplanation(selected!.id),
    enabled: Boolean(selected),
  });

  const gtMut = useMutation({
    mutationFn: () =>
      api.submitGroundTruth({
        model_id: selected!.model_slug || selected!.model_id,
        prediction_id: selected!.prediction_id,
        actual_value: Number.isNaN(Number(gtInput)) ? gtInput : Number(gtInput),
      }),
    onSuccess: () => {
      setGtInput("");
      qc.invalidateQueries({ queryKey: ["predictions"] });
    },
  });

  const items = data?.items || [];
  const total = data?.total || 0;
  const totalPages = Math.max(1, Math.ceil(total / 20));

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Prediction Explorer</h1>
        <p className="text-xs text-muted mt-0.5">
          Inspect individual production prediction payloads, delayed ground-truth outcomes, schema errors, serving latency, and local SHAP attributions.
        </p>
      </div>

      {/* Filters */}
      <Panel className="p-3 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[200px]">
          <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-muted" />
          <input
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            placeholder="Filter by prediction_id..."
            className="h-8 w-full rounded-md border border-border-strong bg-elevated pl-8 pr-3 font-mono text-xs text-foreground"
          />
        </div>
        <select
          value={modelFilter}
          onChange={(e) => {
            setModelFilter(e.target.value);
            setPage(1);
          }}
          className="h-8 rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
        >
          <option value="">All Models</option>
          {models.map((m) => (
            <option key={m.slug} value={m.slug}>
              {m.name}
            </option>
          ))}
        </select>

        <label className="flex items-center gap-1.5 text-xs text-muted cursor-pointer">
          <input
            type="checkbox"
            checked={schemaOnly}
            onChange={(e) => {
              setSchemaOnly(e.target.checked);
              setPage(1);
            }}
          />
          Schema errors only
        </label>
        <label className="flex items-center gap-1.5 text-xs text-muted cursor-pointer">
          <input
            type="checkbox"
            checked={labeledOnly}
            onChange={(e) => {
              setLabeledOnly(e.target.checked);
              setPage(1);
            }}
          />
          Labeled only
        </label>
      </Panel>

      {/* Predictions Table */}
      <Panel className="overflow-x-auto">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="border-b border-border bg-elevated/40 text-[11px] uppercase tracking-wider text-muted">
              <th className="px-4 py-2.5">Prediction ID</th>
              <th className="px-4 py-2.5">Model / Ver</th>
              <th className="px-4 py-2.5">Output</th>
              <th className="px-4 py-2.5">Actual</th>
              <th className="px-4 py-2.5">Confidence</th>
              <th className="px-4 py-2.5">Latency</th>
              <th className="px-4 py-2.5">Provenance</th>
              <th className="px-4 py-2.5">Timestamp</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border font-mono">
            {isLoading ? (
              <tr>
                <td colSpan={8} className="px-4 py-8 text-center text-muted font-sans">
                  Loading prediction events...
                </td>
              </tr>
            ) : items.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-4 py-8 text-center text-muted font-sans">
                  No prediction events match your filters.
                </td>
              </tr>
            ) : (
              items.map((ev) => (
                <tr
                  key={ev.id}
                  onClick={() => setSelected(ev)}
                  className="cursor-pointer hover:bg-elevated/50 transition-colors"
                >
                  <td className="px-4 py-2.5 text-foreground">
                    <div className="flex items-center gap-1.5">
                      <span>{ev.prediction_id}</span>
                      {ev.has_schema_error && <StatusBadge status="warning" size="xs" />}
                    </div>
                  </td>
                  <td className="px-4 py-2.5 text-muted">
                    {ev.model_slug} <span className="text-accent">v{ev.model_version}</span>
                  </td>
                  <td className="px-4 py-2.5 text-foreground font-semibold">
                    {ev.prediction_label ?? ev.prediction ?? "—"}
                  </td>
                  <td className="px-4 py-2.5">
                    {ev.actual_label !== null ? (
                      <span className="text-emerald-400">{ev.actual_label}</span>
                    ) : (
                      <span className="text-muted">pending</span>
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-muted">
                    {ev.confidence != null ? formatMetric(ev.confidence, 3) : "—"}
                  </td>
                  <td className="px-4 py-2.5 text-muted">
                    {ev.latency_ms != null ? `${ev.latency_ms}ms` : "—"}
                  </td>
                  <td className="px-4 py-2.5">
                    {ev.is_simulated ? (
                      <span className="rounded bg-elevated px-1.5 py-0.5 text-[10px] text-muted border border-border">
                        sim:{ev.scenario_tag || "demo"}
                      </span>
                    ) : (
                      <span className="text-emerald-400 text-[10px]">live</span>
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-muted">
                    {formatRelativeTime(ev.timestamp)}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>

        {/* Pagination */}
        <div className="flex items-center justify-between border-t border-border px-4 py-2.5 text-xs text-muted">
          <span>
            Showing page <strong className="text-foreground">{page}</strong> of{" "}
            <strong className="text-foreground">{totalPages}</strong> ({total.toLocaleString()} events)
          </span>
          <div className="flex items-center gap-1.5">
            <Button
              size="sm"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Prev
            </Button>
            <Button
              size="sm"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
      </Panel>

      {/* Slide-over Inspector Drawer */}
      {selected && (
        <div className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-xs">
          <div className="w-full max-w-xl bg-surface border-l border-border h-full overflow-y-auto p-5 space-y-5 shadow-2xl">
            <div className="flex items-start justify-between gap-2 border-b border-border pb-3">
              <div>
                <div className="font-mono text-sm font-semibold text-foreground">
                  {selected.prediction_id}
                </div>
                <div className="text-xs text-muted mt-0.5">
                  {selected.model_slug} v{selected.model_version} •{" "}
                  {new Date(selected.timestamp).toLocaleString()}
                </div>
              </div>
              <button
                onClick={() => setSelected(null)}
                className="text-muted hover:text-foreground"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-3 gap-2.5 font-mono text-xs">
              <div className="rounded-md border border-border bg-elevated p-2.5">
                <div className="text-[10px] text-muted uppercase">Prediction</div>
                <div className="mt-1 text-base font-semibold text-foreground">
                  {selected.prediction_label ?? selected.prediction}
                </div>
              </div>
              <div className="rounded-md border border-border bg-elevated p-2.5">
                <div className="text-[10px] text-muted uppercase">Actual</div>
                <div className="mt-1 text-base font-semibold text-emerald-400">
                  {selected.actual_label ?? "Unlabeled"}
                </div>
              </div>
              <div className="rounded-md border border-border bg-elevated p-2.5">
                <div className="text-[10px] text-muted uppercase">Serving / Ingest</div>
                <div className="mt-1 text-sm font-semibold text-foreground">
                  {selected.latency_ms ?? "—"}ms / {selected.ingestion_ms ?? "—"}ms
                </div>
              </div>
            </div>

            {selected.validation_errors.length > 0 && (
              <div className="rounded-md border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-300 space-y-1">
                <div className="font-semibold">Schema Validation Warnings</div>
                <div className="font-mono text-[11px]">
                  {selected.validation_errors.join(", ")}
                </div>
              </div>
            )}

            {/* Submit Delayed Ground Truth */}
            {selected.actual_label === null && (
              <div className="rounded-md border border-border bg-elevated/60 p-3 space-y-2">
                <div className="text-xs font-semibold">Attach Delayed Ground Truth</div>
                <div className="flex gap-2">
                  <input
                    value={gtInput}
                    onChange={(e) => setGtInput(e.target.value)}
                    placeholder="Enter actual label or numeric outcome..."
                    className="h-8 flex-1 rounded-md border border-border-strong bg-surface px-2.5 font-mono text-xs text-foreground"
                  />
                  <Button
                    variant="primary"
                    onClick={() => gtMut.mutate()}
                    disabled={!gtInput.trim() || gtMut.isPending}
                  >
                    Submit Label
                  </Button>
                </div>
              </div>
            )}

            {/* Input Features */}
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wider text-muted mb-2">
                Input Features
              </h4>
              <div className="rounded-md border border-border bg-canvas p-3 font-mono text-xs space-y-1">
                {Object.entries(selected.features).map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-2">
                    <span className="text-muted">{k}</span>
                    <span className="text-foreground">{String(v)}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Individual Local SHAP Explanation */}
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-wider text-muted mb-2 flex items-center gap-1.5">
                <Sparkles className="h-3.5 w-3.5 text-accent" />
                Local Feature Attribution ({localExplain?.mode || "loading"})
              </h4>
              {explainLoading ? (
                <div className="text-xs text-muted py-4">Computing local SHAP attribution...</div>
              ) : localExplain?.contributions ? (
                <div className="space-y-2">
                  {localExplain.base_value !== undefined && (
                    <div className="font-mono text-[11px] text-muted">
                      Expected base value: {localExplain.base_value} ({localExplain.explainer_type})
                    </div>
                  )}
                  {localExplain.reason && (
                    <div className="rounded-md border border-border bg-elevated p-2.5 text-[11px] text-muted">
                      {localExplain.reason}
                    </div>
                  )}
                  <div className="space-y-1.5">
                    {localExplain.contributions.map((c: any) => {
                      const val = c.shap_value ?? c.baseline_zscore ?? 0;
                      const width = Math.min(100, Math.abs(val) * 140);
                      return (
                        <div key={c.feature} className="rounded border border-border bg-elevated/50 px-2.5 py-1.5">
                          <div className="flex justify-between font-mono text-[11px]">
                            <span>
                              {c.feature} ={" "}
                              <strong className="text-foreground">{String(c.input_value)}</strong>
                            </span>
                            <span
                              className={
                                val >= 0 ? "text-rose-400" : "text-emerald-400"
                              }
                            >
                              {val >= 0 ? `+${val}` : val}
                            </span>
                          </div>
                          <div className="mt-1 h-1.5 w-full rounded bg-canvas overflow-hidden">
                            <div
                              className={`h-full ${val >= 0 ? "bg-rose-500/80" : "bg-emerald-500/80"}`}
                              style={{ width: `${Math.max(4, width)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  <p className="text-[11px] text-muted pt-1">
                    Note: SHAP values represent additive model attribution relative to a background dataset, not causal proof.
                  </p>
                </div>
              ) : null}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
