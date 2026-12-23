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
import { getBrowserDemoEngine } from "@/services/browserDemoEngine";

export const IS_BROWSER_SANDBOX = import.meta.env.VITE_DEMO_RUNTIME === "browser";
export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ||
  (typeof window !== "undefined" && window.location.port !== "5173" && !IS_BROWSER_SANDBOX
    ? `${window.location.origin}/api/v1`
    : "http://127.0.0.1:8000/api/v1");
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
    if (IS_BROWSER_SANDBOX) {
      return { status: "ok", service: "ModelWatch", runtime: "browser-sandbox" };
    }
    const root = API_BASE_URL.replace(/\/api\/v1\/?$/, "");
    const res = await fetch(`${root}/health`);
    if (!res.ok) throw new Error("Backend unavailable");
    return res.json();
  },

  getOverview: async (): Promise<DashboardOverview> =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().getOverview()
      : apiFetch<DashboardOverview>("/dashboard/overview"),

  listModels: async (params?: { search?: string; model_type?: string; health?: string }): Promise<MLModelItem[]> => {
    if (IS_BROWSER_SANDBOX) return getBrowserDemoEngine().listModels(params);
    const qs = new URLSearchParams();
    if (params?.search) qs.set("search", params.search);
    if (params?.model_type) qs.set("model_type", params.model_type);
    if (params?.health) qs.set("health", params.health);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<MLModelItem[]>(`/models${suffix}`);
  },

  getModel: async (modelId: string): Promise<MLModelItem> =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().getModel(modelId)
      : apiFetch<MLModelItem>(`/models/${modelId}`),

  registerModel: async (payload: Record<string, any>): Promise<MLModelItem> =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().registerModel(payload)
      : apiFetch<MLModelItem>("/models", {
          method: "POST",
          body: JSON.stringify(payload),
        }),

  updateModelConfig: async (modelId: string, config: MonitoringConfig): Promise<MonitoringConfig> =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().updateConfig(modelId, config)
      : apiFetch<MonitoringConfig>(`/models/${modelId}/config`, {
          method: "PUT",
          body: JSON.stringify(config),
        }),

  listBaselines: async (modelId: string): Promise<BaselineItem[]> =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().listBaselines(modelId)
      : apiFetch<BaselineItem[]>(`/models/${modelId}/baselines`),

  uploadBaseline: async (
    modelId: string,
    file: File,
    name: string,
    notes: string,
    modelVersion?: string
  ): Promise<BaselineItem> => {
    if (IS_BROWSER_SANDBOX) {
      const existing = getBrowserDemoEngine().listBaselines(modelId);
      const b: BaselineItem = {
        id: `base-upload-${Date.now()}`,
        model_id: modelId,
        model_version_id: "active",
        name,
        source_format: file.name.split(".").pop() || "csv",
        row_count: Math.max(100, Math.round(file.size / 42)),
        feature_types: existing[0]?.feature_types || {},
        feature_profiles: {},
        prediction_profile: {},
        is_active: true,
        notes,
        created_at: new Date().toISOString(),
        superseded_at: null,
      };
      existing.forEach((x) => {
        x.is_active = false;
        x.superseded_at = new Date().toISOString();
      });
      existing.unshift(b);
      return b;
    }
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

  overrideBaselineTypes: async (
    modelId: string,
    baselineId: string,
    feature_types: Record<string, "numerical" | "categorical">
  ) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().listBaselines(modelId)[0]
      : apiFetch<BaselineItem>(`/models/${modelId}/baselines/${baselineId}/types`, {
          method: "PATCH",
          body: JSON.stringify({ feature_types }),
        }),

  triggerEvaluation: async (modelId: string, run_async = false) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().evaluateModel(modelId)
      : apiFetch<any>(`/models/${modelId}/evaluate`, {
          method: "POST",
          body: JSON.stringify({ run_async }),
        }),

  getLatestMonitoring: async (modelId: string, version?: string): Promise<LatestMonitoringData> =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().getLatestMonitoring(modelId)
      : apiFetch<LatestMonitoringData>(
          `/models/${modelId}/monitoring/latest${version ? `?version=${encodeURIComponent(version)}` : ""}`
        ),

  getMonitoringHistory: async (modelId: string) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().getMonitoringHistory(modelId)
      : apiFetch<{ model_slug: string; model_type: string; history: Array<Record<string, any>> }>(
          `/models/${modelId}/monitoring/history`
        ),

  getDriftExplorer: async (modelId?: string): Promise<{ features: FeatureDriftItem[] }> =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().getDriftExplorer(modelId)
      : apiFetch<{ features: FeatureDriftItem[] }>(
          `/drift/explorer${modelId ? `?model_id=${encodeURIComponent(modelId)}` : ""}`
        ),

  getGlobalExplainability: async (modelId: string) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().getGlobalExplainability(modelId)
      : apiFetch<any>(`/models/${modelId}/explainability/global`),

  getLocalExplanation: async (eventId: string) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().getLocalExplanation(eventId)
      : apiFetch<any>(`/predictions/${eventId}/explain`),

  compareModels: async (modelId: string, compareWithModelId?: string) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().compareModels(modelId, compareWithModelId)
      : apiFetch<any>(
          `/models/${modelId}/compare${compareWithModelId ? `?compare_with_model_id=${encodeURIComponent(compareWithModelId)}` : ""}`
        ),

  exportDataDoctor: async (modelId: string) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().exportDataDoctor(modelId)
      : apiFetch<any>(`/models/${modelId}/quality/datadoctor-export`),

  listPredictions: async (params: Record<string, string | number | boolean | undefined>) => {
    if (IS_BROWSER_SANDBOX) return getBrowserDemoEngine().listPredictions(params);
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

  submitGroundTruth: async (payload: {
    model_id: string;
    prediction_id: string;
    actual_value: string | number;
  }) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().submitGroundTruth(payload)
      : apiFetch<any>("/ground-truth", {
          method: "POST",
          body: JSON.stringify(payload),
        }),

  listIncidents: async (params?: { model_id?: string; status?: string; severity?: string }): Promise<IncidentItem[]> => {
    if (IS_BROWSER_SANDBOX) return getBrowserDemoEngine().listIncidents(params);
    const qs = new URLSearchParams();
    if (params?.model_id) qs.set("model_id", params.model_id);
    if (params?.status) qs.set("status", params.status);
    if (params?.severity) qs.set("severity", params.severity);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return apiFetch<IncidentItem[]>(`/incidents${suffix}`);
  },

  actionIncident: async (incidentId: string, action: "acknowledge" | "resolve" | "reopen", note?: string) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().actionIncident(incidentId, action, note)
      : apiFetch<IncidentItem>(`/incidents/${incidentId}/action`, {
          method: "POST",
          body: JSON.stringify({ action, note }),
        }),

  listAlertRules: async (modelId: string): Promise<AlertRuleItem[]> =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().listAlertRules(modelId)
      : apiFetch<AlertRuleItem[]>(`/models/${modelId}/alert-rules`),

  createAlertRule: async (modelId: string, payload: Record<string, any>) =>
    apiFetch<AlertRuleItem>(`/models/${modelId}/alert-rules`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  toggleAlertRule: async (ruleId: string, enabled: boolean) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().toggleAlertRule(ruleId, enabled)
      : apiFetch<AlertRuleItem>(`/alert-rules/${ruleId}?enabled=${enabled}`, {
          method: "PATCH",
        }),

  listJobs: async () => (IS_BROWSER_SANDBOX ? [] : apiFetch<any[]>("/jobs")),

  listScenarios: async () => apiFetch<{ demo_models: string[]; scenarios: any[]; provenance: string }>("/simulator/scenarios"),

  runScenario: async (payload: {
    model_slug: string;
    scenario: string;
    count?: number;
    include_ground_truth?: boolean;
  }) =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().runScenario(payload)
      : apiFetch<any>("/simulator/run", {
          method: "POST",
          body: JSON.stringify({ ...payload, run_evaluation: true }),
        }),

  resetDemo: async () =>
    IS_BROWSER_SANDBOX
      ? getBrowserDemoEngine().reset()
      : apiFetch<any>("/simulator/reset", { method: "POST" }),
};
