import { useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Check, CheckCircle2, RotateCcw } from "lucide-react";
import { api } from "@/services/api";
import { Button, EmptyState, Panel, StatusBadge } from "@/components/ui/primitives";
import { formatRelativeTime } from "@/lib/utils";

export function IncidentsPage() {
  const qc = useQueryClient();
  const [statusFilter, setStatusFilter] = useState("");
  const [severityFilter, setSeverityFilter] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [resolutionNote, setResolutionNote] = useState("");

  const { data: incidents = [], isLoading } = useQuery({
    queryKey: ["incidents", statusFilter, severityFilter],
    queryFn: () =>
      api.listIncidents({
        status: statusFilter || undefined,
        severity: severityFilter || undefined,
      }),
  });

  const actionMut = useMutation({
    mutationFn: ({
      id,
      action,
      note,
    }: {
      id: string;
      action: "acknowledge" | "resolve" | "reopen";
      note?: string;
    }) => api.actionIncident(id, action, note),
    onSuccess: () => {
      setResolutionNote("");
      qc.invalidateQueries({ queryKey: ["incidents"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
  });

  const selected = incidents.find((i) => i.id === selectedId) || incidents[0] || null;

  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Incidents & Alerts</h1>
          <p className="text-xs text-muted mt-0.5">
            Deduplicated monitoring incidents with supporting statistical evidence, cooldown tracking, and investigation checklists.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="h-8 rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
          >
            <option value="">All Statuses</option>
            <option value="open">Open</option>
            <option value="acknowledged">Acknowledged</option>
            <option value="resolved">Resolved</option>
          </select>
          <select
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value)}
            className="h-8 rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
          >
            <option value="">All Severities</option>
            <option value="critical">Critical</option>
            <option value="warning">Warning</option>
            <option value="info">Informational</option>
          </select>
        </div>
      </div>

      {isLoading ? (
        <Panel className="p-8 text-center text-xs text-muted">Loading incidents...</Panel>
      ) : incidents.length === 0 ? (
        <EmptyState
          icon={<CheckCircle2 className="h-5 w-5 text-emerald-400" />}
          title="No incidents matching filter"
          description="All alert rules are currently clear for this filter selection. Trigger a drift or latency scenario in the Overview simulator to see real-time alerting and deduplication."
        />
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-4">
          {/* Incident List */}
          <Panel className="lg:col-span-2 divide-y divide-border max-h-[680px] overflow-y-auto">
            {incidents.map((inc) => (
              <button
                key={inc.id}
                onClick={() => setSelectedId(inc.id)}
                className={`w-full text-left px-4 py-3 transition-colors ${
                  selected?.id === inc.id ? "bg-accent/10 border-l-2 border-l-accent" : "hover:bg-elevated/50"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <StatusBadge status={inc.severity} size="xs" />
                  <StatusBadge status={inc.status} size="xs" />
                </div>
                <div className="mt-1.5 text-xs font-semibold text-foreground">
                  {inc.title}
                </div>
                <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-muted">
                  <span>
                    {inc.model_slug} v{inc.model_version || "1.0"}
                  </span>
                  <span>
                    ×{inc.occurrence_count} • {formatRelativeTime(inc.created_at)}
                  </span>
                </div>
              </button>
            ))}
          </Panel>

          {/* Incident Detail & Evidence */}
          {selected && (
            <Panel className="lg:col-span-3 p-5 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border pb-4">
                <div>
                  <div className="flex items-center gap-2">
                    <AlertTriangle className="h-4 w-4 text-amber-400" />
                    <h2 className="text-base font-semibold text-foreground">{selected.title}</h2>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-xs text-muted">
                    <Link
                      to={`/models/${selected.model_slug}`}
                      className="text-accent hover:underline"
                    >
                      {selected.model_name} ({selected.model_slug})
                    </Link>
                    <span>•</span>
                    <span>v{selected.model_version || "1.0.0"}</span>
                    <span>•</span>
                    <span>Triggered {selected.occurrence_count}×</span>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge status={selected.severity} />
                  <StatusBadge status={selected.status} />
                </div>
              </div>

              <div className="rounded-md border border-border bg-elevated/60 p-3 text-xs text-foreground">
                {selected.condition_summary}
              </div>

              <div className="grid grid-cols-3 gap-3 font-mono text-xs">
                <div className="rounded-md border border-border bg-canvas p-3">
                  <div className="text-[10px] uppercase text-muted">Observed Value</div>
                  <div className="mt-1 text-sm font-semibold text-foreground">
                    {selected.observed_value !== null ? selected.observed_value.toFixed(4) : "—"}
                  </div>
                </div>
                <div className="rounded-md border border-border bg-canvas p-3">
                  <div className="text-[10px] uppercase text-muted">Configured Threshold</div>
                  <div className="mt-1 text-sm font-semibold text-foreground">
                    {selected.threshold_value !== null ? selected.threshold_value.toFixed(4) : "—"}
                  </div>
                </div>
                <div className="rounded-md border border-border bg-canvas p-3">
                  <div className="text-[10px] uppercase text-muted">First Detected</div>
                  <div className="mt-1 text-xs text-foreground">
                    {new Date(selected.created_at).toLocaleString()}
                  </div>
                </div>
              </div>

              {/* Investigation Checklist */}
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-muted mb-2">
                  Suggested Investigation Steps
                </h3>
                <ul className="space-y-1.5 text-xs text-foreground">
                  {selected.investigation_steps.map((step, i) => (
                    <li key={i} className="flex items-start gap-2 rounded border border-border bg-elevated/40 px-3 py-2">
                      <span className="font-mono text-accent">{i + 1}.</span>
                      <span>{step}</span>
                    </li>
                  ))}
                </ul>
              </div>

              {/* Supporting Evidence JSON */}
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wider text-muted mb-2">
                  Supporting Statistical Evidence
                </h3>
                <pre className="max-h-44 overflow-auto rounded-md border border-border bg-canvas p-3 font-mono text-[11px] text-muted">
                  {JSON.stringify(selected.evidence_json, null, 2)}
                </pre>
              </div>

              {/* Resolution Actions */}
              <div className="border-t border-border pt-4 space-y-2.5">
                {selected.status !== "resolved" && (
                  <input
                    value={resolutionNote}
                    onChange={(e) => setResolutionNote(e.target.value)}
                    placeholder="Optional resolution note (e.g., upstream pricing promotion verified)..."
                    className="h-8 w-full rounded-md border border-border-strong bg-elevated px-3 text-xs text-foreground"
                  />
                )}
                {selected.resolution_note && (
                  <div className="text-xs text-emerald-400 font-mono">
                    Resolution note: {selected.resolution_note}
                  </div>
                )}
                <div className="flex flex-wrap gap-2">
                  {selected.status === "open" && (
                    <Button
                      variant="secondary"
                      onClick={() => actionMut.mutate({ id: selected.id, action: "acknowledge" })}
                    >
                      <Check className="h-3.5 w-3.5" /> Acknowledge
                    </Button>
                  )}
                  {selected.status !== "resolved" ? (
                    <Button
                      variant="primary"
                      onClick={() =>
                        actionMut.mutate({
                          id: selected.id,
                          action: "resolve",
                          note: resolutionNote || undefined,
                        })
                      }
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" /> Resolve Incident
                    </Button>
                  ) : (
                    <Button
                      variant="secondary"
                      onClick={() => actionMut.mutate({ id: selected.id, action: "reopen" })}
                    >
                      <RotateCcw className="h-3.5 w-3.5" /> Reopen
                    </Button>
                  )}
                </div>
              </div>
            </Panel>
          )}
        </div>
      )}
    </div>
  );
}
