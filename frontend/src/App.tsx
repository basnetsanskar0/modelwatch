import { useCallback, useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { api } from "@/services/api";
import { AppShell } from "@/components/layout/AppShell";
import { SignatureLoadingScreen } from "@/features/loading/SignatureLoadingScreen";
import { OverviewPage } from "@/pages/OverviewPage";
import { ModelRegistryPage } from "@/pages/ModelRegistryPage";
import { ModelDetailPage } from "@/pages/ModelDetailPage";
import { DriftExplorerPage } from "@/pages/DriftExplorerPage";
import { CompareModelsPage } from "@/pages/CompareModelsPage";
import { PredictionExplorerPage } from "@/pages/PredictionExplorerPage";
import { IncidentsPage } from "@/pages/IncidentsPage";
import { IntegrationPage } from "@/pages/IntegrationPage";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      retry: 1,
    },
  },
});

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/models" element={<ModelRegistryPage />} />
        <Route path="/models/:modelId" element={<ModelDetailPage />} />
        <Route path="/drift" element={<DriftExplorerPage />} />
        <Route path="/compare" element={<CompareModelsPage />} />
        <Route path="/predictions" element={<PredictionExplorerPage />} />
        <Route path="/incidents" element={<IncidentsPage />} />
        <Route path="/integration" element={<IntegrationPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  );
}

export default function App() {
  const [showSplash, setShowSplash] = useState(true);
  const [backendReady, setBackendReady] = useState(false);

  useEffect(() => {
    let active = true;
    // Hydrate real API readiness + prefetch overview while signature loading plays
    Promise.allSettled([
      api.health(),
      queryClient.prefetchQuery({ queryKey: ["overview"], queryFn: api.getOverview }),
    ]).finally(() => {
      if (active) setBackendReady(true);
    });
    return () => {
      active = false;
    };
  }, []);

  const handleSplashComplete = useCallback(() => {
    setShowSplash(false);
  }, []);

  return (
    <QueryClientProvider client={queryClient}>
      {showSplash && (
        <SignatureLoadingScreen
          ready={backendReady}
          onComplete={handleSplashComplete}
        />
      )}
      <BrowserRouter basename={import.meta.env.BASE_URL}>
        <AppRoutes />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
