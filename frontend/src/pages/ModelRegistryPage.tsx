import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  useReactTable,
  getCoreRowModel,
  getSortedRowModel,
  flexRender,
  createColumnHelper,
  type SortingState,
} from "@tanstack/react-table";
import { ArrowUpDown, Plus, Search, X } from "lucide-react";
import { api } from "@/services/api";
import type { MLModelItem, ModelTaskType } from "@/types/api";
import { Button, Panel, StatusBadge } from "@/components/ui/primitives";
import { formatRelativeTime } from "@/lib/utils";

const columnHelper = createColumnHelper<MLModelItem>();

export function ModelRegistryPage() {
  const qc = useQueryClient();
  const [search, setSearch] = useState("");
  const [taskFilter, setTaskFilter] = useState("");
  const [sorting, setSorting] = useState<SortingState>([]);
  const [showModal, setShowModal] = useState(false);

  // Registration form state
  const [slug, setSlug] = useState("");
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [modelType, setModelType] = useState<ModelTaskType>("binary_classification");
  const [framework, setFramework] = useState("scikit-learn");
  const [version, setVersion] = useState("1.0.0");
  const [owner, setOwner] = useState("ml-engineering");
  const [schemaText, setSchemaText] = useState(
    '{\n  "feature_a": {"dtype": "numerical", "required": true},\n  "segment": {"dtype": "categorical", "required": true}\n}'
  );
  const [formError, setFormError] = useState<string | null>(null);

  const { data: models = [], isLoading } = useQuery({
    queryKey: ["models", search, taskFilter],
    queryFn: () =>
      api.listModels({
        search: search || undefined,
        model_type: taskFilter || undefined,
      }),
  });

  const registerMut = useMutation({
    mutationFn: async () => {
      let parsedSchema = {};
      if (schemaText.trim()) {
        parsedSchema = JSON.parse(schemaText);
      }
      return api.registerModel({
        slug: slug.trim().toLowerCase(),
        name: name.trim(),
        description: description.trim(),
        model_type: modelType,
        prediction_task: modelType === "regression" ? "regression" : "classification",
        framework,
        owner,
        version,
        feature_schema: parsedSchema,
      });
    },
    onSuccess: () => {
      setShowModal(false);
      setSlug("");
      setName("");
      setDescription("");
      setFormError(null);
      qc.invalidateQueries({ queryKey: ["models"] });
      qc.invalidateQueries({ queryKey: ["overview"] });
    },
    onError: (err: Error) => {
      setFormError(err.message);
    },
  });

  const columns = useMemo(
    () => [
      columnHelper.accessor("name", {
        header: "Model",
        cell: (info) => {
          const m = info.row.original;
          return (
            <Link to={`/models/${m.slug}`} className="group block">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-foreground group-hover:text-accent transition-colors">
                  {m.name}
                </span>
                {m.is_demo && (
                  <span className="rounded bg-accent/10 px-1.5 py-0.5 font-mono text-[10px] text-accent">
                    DEMO
                  </span>
                )}
              </div>
              <div className="font-mono text-[11px] text-muted">{m.slug}</div>
            </Link>
          );
        },
      }),
      columnHelper.accessor("current_health", {
        header: "Health",
        cell: (info) => <StatusBadge status={info.getValue()} size="xs" />,
      }),
      columnHelper.accessor("active_version", {
        header: "Version",
        cell: (info) => (
          <span className="font-mono text-xs text-foreground">
            v{info.getValue() || "—"}
          </span>
        ),
      }),
      columnHelper.accessor("model_type", {
        header: "Task Type",
        cell: (info) => (
          <span className="font-mono text-xs text-muted">
            {info.getValue().replace("_", " ")}
          </span>
        ),
      }),
      columnHelper.accessor("framework", {
        header: "Framework",
        cell: (info) => <span className="text-xs text-muted">{info.getValue()}</span>,
      }),
      columnHelper.accessor("prediction_count", {
        header: "Predictions",
        cell: (info) => (
          <span className="font-mono text-xs tabular-nums text-foreground">
            {info.getValue().toLocaleString()}
          </span>
        ),
      }),
      columnHelper.accessor("open_incident_count", {
        header: "Open Alerts",
        cell: (info) => {
          const cnt = info.getValue();
          return (
            <span
              className={`font-mono text-xs ${
                cnt > 0 ? "text-rose-400 font-semibold" : "text-muted"
              }`}
            >
              {cnt}
            </span>
          );
        },
      }),
      columnHelper.accessor("last_evaluation_at", {
        header: "Last Evaluated",
        cell: (info) => (
          <span className="font-mono text-xs text-muted">
            {formatRelativeTime(info.getValue())}
          </span>
        ),
      }),
    ],
    []
  );

  const table = useReactTable({
    data: models,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Model Registry</h1>
          <p className="text-xs text-muted mt-0.5">
            Register production models for event-based or artifact-backed observability.
          </p>
        </div>
        <Button variant="primary" onClick={() => setShowModal(true)}>
          <Plus className="h-3.5 w-3.5" /> Register Model
        </Button>
      </div>

      {/* Filters */}
      <Panel className="p-3 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-muted" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search models by name, slug, or description..."
            className="h-8 w-full rounded-md border border-border-strong bg-elevated pl-8 pr-3 text-xs text-foreground placeholder:text-muted focus:outline-none focus:border-accent"
          />
        </div>
        <select
          value={taskFilter}
          onChange={(e) => setTaskFilter(e.target.value)}
          className="h-8 rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
        >
          <option value="">All Task Types</option>
          <option value="binary_classification">Binary Classification</option>
          <option value="multiclass_classification">Multiclass Classification</option>
          <option value="regression">Regression</option>
        </select>
      </Panel>

      {/* Sortable Registry Table */}
      <Panel className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id} className="border-b border-border bg-elevated/40">
                {hg.headers.map((header) => (
                  <th
                    key={header.id}
                    onClick={header.column.getToggleSortingHandler()}
                    className="cursor-pointer select-none px-4 py-2.5 text-[11px] font-semibold uppercase tracking-wider text-muted hover:text-foreground"
                  >
                    <div className="flex items-center gap-1">
                      {flexRender(header.column.columnDef.header, header.getContext())}
                      <ArrowUpDown className="h-3 w-3 opacity-50" />
                    </div>
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody className="divide-y divide-border">
            {isLoading ? (
              <tr>
                <td colSpan={columns.length} className="px-4 py-8 text-center text-xs text-muted">
                  Loading registered models...
                </td>
              </tr>
            ) : table.getRowModel().rows.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="px-4 py-8 text-center text-xs text-muted">
                  No models match the active filter.
                </td>
              </tr>
            ) : (
              table.getRowModel().rows.map((row) => (
                <tr key={row.id} className="hover:bg-elevated/40 transition-colors">
                  {row.getVisibleCells().map((cell) => (
                    <td key={cell.id} className="px-4 py-3 text-xs">
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </td>
                  ))}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </Panel>

      {/* Register Model Modal */}
      {showModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <Panel className="w-full max-w-lg overflow-hidden shadow-2xl">
            <div className="flex items-center justify-between border-b border-border px-4 py-3">
              <div>
                <h2 className="text-sm font-semibold">Register Model for Monitoring</h2>
                <p className="text-[11px] text-muted">
                  No model artifact upload required for prediction-event monitoring.
                </p>
              </div>
              <button
                onClick={() => setShowModal(false)}
                className="text-muted hover:text-foreground"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                registerMut.mutate();
              }}
              className="p-4 space-y-3"
            >
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-[11px] font-medium text-muted mb-1">
                    Model Slug *
                  </label>
                  <input
                    required
                    value={slug}
                    onChange={(e) => setSlug(e.target.value)}
                    placeholder="e.g. fraud-scorer"
                    className="h-8 w-full rounded-md border border-border-strong bg-elevated px-2.5 font-mono text-xs text-foreground"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-muted mb-1">
                    Display Name *
                  </label>
                  <input
                    required
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Payment Fraud Scorer"
                    className="h-8 w-full rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
                  />
                </div>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-muted mb-1">
                  Description
                </label>
                <input
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="Purpose, domain, and target outcome"
                  className="h-8 w-full rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
                />
              </div>

              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className="block text-[11px] font-medium text-muted mb-1">
                    Model Type
                  </label>
                  <select
                    value={modelType}
                    onChange={(e) => setModelType(e.target.value as ModelTaskType)}
                    className="h-8 w-full rounded-md border border-border-strong bg-elevated px-2 text-xs text-foreground"
                  >
                    <option value="binary_classification">Binary Classif.</option>
                    <option value="multiclass_classification">Multiclass</option>
                    <option value="regression">Regression</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-muted mb-1">
                    Framework
                  </label>
                  <input
                    value={framework}
                    onChange={(e) => setFramework(e.target.value)}
                    className="h-8 w-full rounded-md border border-border-strong bg-elevated px-2.5 text-xs text-foreground"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-muted mb-1">
                    Version
                  </label>
                  <input
                    value={version}
                    onChange={(e) => setVersion(e.target.value)}
                    className="h-8 w-full rounded-md border border-border-strong bg-elevated px-2.5 font-mono text-xs text-foreground"
                  />
                </div>
              </div>

              <div>
                <label className="block text-[11px] font-medium text-muted mb-1">
                  Input Feature Schema (JSON)
                </label>
                <textarea
                  rows={4}
                  value={schemaText}
                  onChange={(e) => setSchemaText(e.target.value)}
                  className="w-full rounded-md border border-border-strong bg-elevated p-2.5 font-mono text-[11px] text-foreground"
                />
              </div>

              {formError && (
                <div className="rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-400">
                  {formError}
                </div>
              )}

              <div className="flex justify-end gap-2 pt-2 border-t border-border">
                <Button type="button" variant="secondary" onClick={() => setShowModal(false)}>
                  Cancel
                </Button>
                <Button type="submit" variant="primary" disabled={registerMut.isPending}>
                  {registerMut.isPending ? "Registering..." : "Create Model"}
                </Button>
              </div>
            </form>
          </Panel>
        </div>
      )}
    </div>
  );
}
