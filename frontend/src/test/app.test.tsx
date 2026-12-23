import { describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { StatusBadge, MetricTile } from "@/components/ui/primitives";
import { OverviewPage } from "@/pages/OverviewPage";
import { api } from "@/services/api";

describe("ModelWatch Frontend UI", () => {
  it("renders status badges and metric tiles cleanly", () => {
    render(
      <div>
        <StatusBadge status="critical" />
        <MetricTile label="Registered Models" value={3} subtext="2 healthy" />
      </div>
    );
    expect(screen.getByText(/critical/i)).toBeInTheDocument();
    expect(screen.getByText("Registered Models")).toBeInTheDocument();
    expect(screen.getByText("3")).toBeInTheDocument();
  });

  it("renders backend-driven Overview Dashboard KPIs and simulator controls", async () => {
    vi.spyOn(api, "getOverview").mockResolvedValue({
      kpis: {
        registered_models: 3,
        models_with_issues: 1,
        healthy_models: 2,
        total_predictions: 840,
        predictions_24h: 320,
        open_incidents: 2,
        critical_incidents: 1,
      },
      models: [
        {
          id: "m1",
          slug: "customer-churn",
          name: "Customer Churn Classifier",
          model_type: "binary_classification",
          framework: "scikit-learn",
          owner: "growth-ml-team",
          is_demo: true,
          active_version: "1.1.0",
          health: "warning",
          prediction_count: 350,
          open_incidents: 2,
          last_evaluation_at: new Date().toISOString(),
          summary: {
            max_feature_psi: 0.184,
            performance_status: "healthy",
            performance_metrics: { f1: 0.842 },
            serving_latency_p95_ms: 41.2,
          },
          sparkline: [],
        },
      ],
      recent_drift_events: [],
      active_alerts: [],
      recent_activity: [],
      volume_series: [],
    });

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter>
          <OverviewPage />
        </MemoryRouter>
      </QueryClientProvider>
    );

    await waitFor(() => {
      expect(screen.getByText("Model Health Command Center")).toBeInTheDocument();
    });
    expect(screen.getByText("Customer Churn Classifier")).toBeInTheDocument();
    expect(screen.getByText("Live Demo Traffic Simulator")).toBeInTheDocument();
    expect(screen.getByText("Run Scenario")).toBeInTheDocument();
  });
});
