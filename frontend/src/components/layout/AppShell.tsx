import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  Boxes,
  Code2,
  GitCompareArrows,
  LayoutDashboard,
  Moon,
  Radio,
  Sun,
  Waves,
} from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { api, IS_BROWSER_SANDBOX } from "@/services/api";
import { useTheme } from "@/hooks/useTheme";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/models", label: "Model Registry", icon: Boxes },
  { to: "/drift", label: "Drift Explorer", icon: Waves },
  { to: "/compare", label: "Version Compare", icon: GitCompareArrows },
  { to: "/predictions", label: "Prediction Explorer", icon: Activity },
  { to: "/incidents", label: "Incidents & Alerts", icon: AlertTriangle },
  { to: "/integration", label: "Integration & API", icon: Code2 },
];

export function AppShell() {
  const { theme, toggleTheme } = useTheme();
  const location = useLocation();
  const { data: overview } = useQuery({
    queryKey: ["overview"],
    queryFn: api.getOverview,
    refetchInterval: 30000,
  });

  const openAlerts = overview?.kpis?.open_incidents ?? 0;

  return (
    <div className="min-h-screen bg-canvas text-foreground flex">
      {/* Persistent left navigation rail */}
      <aside className="hidden md:flex md:w-56 lg:w-60 shrink-0 flex-col border-r border-border bg-surface/95">
        <div className="flex h-14 items-center gap-2.5 border-b border-border px-4">
          <div className="flex h-7 w-7 items-center justify-center rounded-md border border-accent/40 bg-accent/15">
            <svg viewBox="0 0 28 28" className="h-4 w-4" fill="none">
              <path
                d="M3 18L9 11L14.5 16L21 7.5L25 10"
                stroke="#818CF8"
                strokeWidth="2.4"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle cx="21" cy="7.5" r="2.6" fill="#10B981" />
            </svg>
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold tracking-tight">
              Model<span className="text-accent">Watch</span>
            </div>
            <div className="font-mono text-[10px] text-muted">ML Observability</div>
          </div>
        </div>

        <nav className="flex-1 space-y-0.5 p-2.5" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) =>
                  cn(
                    "group flex items-center justify-between rounded-md px-2.5 py-2 text-[13px] font-medium transition-colors",
                    isActive
                      ? "bg-accent/15 text-foreground border border-accent/25"
                      : "text-muted hover:bg-elevated/80 hover:text-foreground border border-transparent"
                  )
                }
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4 shrink-0" />
                  {item.label}
                </span>
                {item.to === "/incidents" && openAlerts > 0 && (
                  <span className="rounded bg-rose-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-rose-400">
                    {openAlerts}
                  </span>
                )}
              </NavLink>
            );
          })}
        </nav>

        {/* System Status Footer */}
        <div className="border-t border-border p-3 space-y-2.5">
          <div className="flex items-center justify-between rounded-md border border-border bg-elevated/60 px-2.5 py-2">
            <div className="flex items-center gap-2">
              <Radio className="h-3.5 w-3.5 text-emerald-400" />
              <span className="font-mono text-[11px] text-muted">Engine Live</span>
            </div>
            <span className="font-mono text-[10px] text-emerald-400">v1.0</span>
          </div>
          <button
            onClick={toggleTheme}
            className="flex w-full items-center justify-between rounded-md border border-border px-2.5 py-1.5 text-xs text-muted hover:bg-elevated hover:text-foreground transition-colors"
            aria-label="Toggle color theme"
          >
            <span>{theme === "dark" ? "Dark Graphite" : "Light Precision"}</span>
            {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Compact Top Bar */}
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between border-b border-border bg-canvas/85 backdrop-blur-md px-4 lg:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <span className="md:hidden font-semibold text-sm">
              Model<span className="text-accent">Watch</span>
            </span>
            <div className="hidden sm:flex items-center gap-2 font-mono text-xs text-muted">
              <span>workspace</span>
              <span>/</span>
              <span className="text-foreground font-medium">
                {location.pathname === "/"
                  ? "overview"
                  : location.pathname.replace(/^\//, "")}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="hidden lg:flex items-center gap-1.5 rounded-md border border-border bg-surface px-2.5 py-1 text-[11px] text-muted">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              <span>{IS_BROWSER_SANDBOX ? "GitHub Pages Sandbox" : "Demo Mode Active"}</span>
              <span className="text-border-strong">|</span>
              <span className="font-mono text-foreground">
                {overview?.kpis?.registered_models ?? 0} models
              </span>
            </div>
            <button
              onClick={toggleTheme}
              className="md:hidden rounded-md border border-border p-1.5 text-muted hover:text-foreground"
              aria-label="Toggle theme"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {/* Mobile Nav Strip */}
        <div className="flex md:hidden gap-1 overflow-x-auto border-b border-border bg-surface px-3 py-2">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                cn(
                  "shrink-0 rounded-md px-2.5 py-1 text-xs font-medium",
                  isActive ? "bg-accent/15 text-foreground" : "text-muted"
                )
              }
            >
              {item.label}
            </NavLink>
          ))}
        </div>

        <main className="flex-1 p-4 lg:p-6 max-w-[1600px] w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
