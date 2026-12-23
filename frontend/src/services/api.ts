import type {
  AlertRuleItem,
  BaselineItem,
  DashboardOverview,
  FeatureDriftItem,
  IncidentItem,
  LatestMonitoringData,
  MLModelItem,
  MonitoringConfig,
  PredictionEventItem,
} from "@/types/api";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000/api/v1";
export const API_KEY =
  import.meta.env.VITE_API_KEY || "mw-dev-key-local";

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("X-API-Key", API_KEY);
  if (!(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers,
  });

  if (!res.ok) {
    let msg = `API error ${res.status}`;
    try {
      const errBody = await res.json();
      msg = errBody?.detail?.message || errBody?.message || JSON.stringify(errBody);
    } catch {
      // ignore json parse error
    }
    throw new Error(msg);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return res.json();
}

export const api = {
  health: async () => {
    const root = API_BASE_URL.replace(/\/api\/v1\/?$/, "");
    const res = await fetch(`${root}/health`);
    if (!res.ok) throw new Error("Backend unavailable");
    return res.json();
  },

  getOverview: () => apiFetch<DashboardOverview>("/dashboard/overview"),

  listModels: (params?: { search?: string; model_type?: string; health?: string }) => {
    const qs = new URLSearchParams();
    if (params?.search) qs.set("search", params.search);
    if (params?.model_type) qs.set("model_type", params.model_type);
    if (params?.health) qs.set("health", params.health);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<MLModelItem[]>(`/models${suffix}`);
  },

  getModel: (modelId: string) => apiFetch<MLModelItem>(`/models/${modelId}`),

  registerModel: (payload: Record<string, any>) =>
    apiFetch<MLModelItem>("/models", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  updateModelConfig: (modelId: string, config: MonitoringConfig) =>
    apiFetch<MonitoringConfig>(`/models/${modelId}/config`, {
      method: "PUT",
      body: JSON.stringify(config),
    }),

  listBaselines: (modelId: string) =>
    apiFetch<BaselineItem[]>(`/models/${modelId}/baselines`),

  uploadBaseline: (
    modelId: string,
    file: File,
    name: string,
    notes: string,
    modelVersion?: string
  ) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", name);
    fd.append("notes", notes);
    if (modelVersion) fd.append("model_version", modelVersion);
    return apiFetch<BaselineItem>(`/models/${modelId}/baselines`, {
      method: "POST",
      body: fd,
    });
  },

  overrideBaselineTypes: (
    modelId: string,
    baselineId: string,
    feature_types: Record<string, "numerical" | "categorical">
  ) =>
    apiFetch<BaselineItem>(`/models/${modelId}/baselines/${baselineId}/types`, {
      method: "PATCH",
      body: JSON.stringify({ feature_types }),
    }),

  triggerEvaluation: (modelId: string, run_async = false) =>
    apiFetch<any>(`/models/${modelId}/evaluate`, {
      method: "POST",
      body: JSON.stringify({ run_async }),
    }),

  getLatestMonitoring: (modelId: string, version?: string) =>
    apiFetch<LatestMonitoringData>(
      `/models/${modelId}/monitoring/latest${version ? `?version=${encodeURIComponent(version)}` : ""}`
    ),

  getMonitoringHistory: (modelId: string) =>
    apiFetch<{ model_slug: string; model_type: string; history: Array<Record<string, any>> }>(
      `/models/${modelId}/monitoring/history`
    ),

  getDriftExplorer: (modelId?: string) =>
    apiFetch<{ features: FeatureDriftItem[] }>(
      `/drift/explorer${modelId ? `?model_id=${encodeURIComponent(modelId)}` : ""}`
    ),

  getGlobalExplainability: (modelId: string) =>
    apiFetch<any>(`/models/${modelId}/explainability/global`),

  getLocalExplanation: (eventId: string) =>
    apiFetch<any>(`/predictions/${eventId}/explain`),

  compareModels: (modelId: string, compareWithModelId?: string) =>
    apiFetch<any>(
      `/models/${modelId}/compare${compareWithModelId ? `?compare_with_model_id=${encodeURIComponent(compareWithModelId)}` : ""}`
    ),

  exportDataDoctor: (modelId: string) =>
    apiFetch<any>(`/models/${modelId}/quality/datadoctor-export`),

  listPredictions: (params: Record<string, string | number | boolean | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== false) qs.set(k, String(v));
    });
    return apiFetch<{
      items: PredictionEventItem[];
      total: number;
      page: number;
      page_size: number;
    }>(`/predictions?${qs.toString()}`);
  },

  submitGroundTruth: (payload: {
    model_id: string;
    prediction_id: string;
    actual_value: string | number;
  }) =>
    apiFetch<any>("/ground-truth", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listIncidents: (params?: { model_id?: string; status?: string; severity?: string }) => {
    const qs = new URLSearchParams();
    if (params?.model_id) qs.set("model_id", params.model_id);
    if (params?.status) qs.set("status", params.status);
    if (params?.severity) qs.set("severity", params.severity);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<IncidentItem[]>(`/incidents${suffix}`);
  },

  actionIncident: (incidentId: string, action: "acknowledge" | "resolve" | "reopen", note?: string) =>
    apiFetch<IncidentItem>(`/incidents/${incidentId}/action`, {
      method: "POST",
      body: JSON.stringify({ action, note }),
    }),

  listAlertRules: (modelId: string) =>
    apiFetch<AlertRuleItem[]>(`/models/${modelId}/alert-rules`),

  createAlertRule: (modelId: string, payload: Record<string, any>) =>
    apiFetch<AlertRuleItem>(`/models/${modelId}/alert-rules`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  toggleAlertRule: (ruleId: string, enabled: boolean) =>
    apiFetch<AlertRuleItem>(`/alert-rules/${ruleId}?enabled=${enabled}`, {
      method: "PATCH",
    }),

  listJobs: () => apiFetch<any[]>("/jobs"),

  listScenarios: () => apiFetch<{ demo_models: string[]; scenarios: any[]; provenance: string }>("/simulator/scenarios"),

  runScenario: (payload: {
    model_slug: string;
    scenario: string;
    count?: number;
    include_ground_truth?: boolean;
  }) =>
    apiFetch<any>("/simulator/run", {
      method: "POST",
      body: JSON.stringify({ ...payload, run_evaluation: true }),
    }),

  resetDemo: () => apiFetch<any>("/simulator/reset", { method: "POST" }),
};
