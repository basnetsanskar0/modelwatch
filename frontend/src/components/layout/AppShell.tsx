import { useEffect, useRef } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  Boxes,
  Code2,
  GitCompareArrows,
  LayoutDashboard,
  Moon,
  Sun,
  Waves,
} from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { api, IS_BROWSER_SANDBOX } from "@/services/api";
import { useTheme, type ThemeMode } from "@/hooks/useTheme";
import { cn } from "@/lib/utils";

const NAV_GROUPS = [
  {
    label: "Observe",
    items: [
      { to: "/", label: "Overview", icon: LayoutDashboard, end: true, keyHint: "O" },
      { to: "/models", label: "Models", icon: Boxes, keyHint: "M" },
      { to: "/drift", label: "Drift", icon: Waves, keyHint: "D" },
      { to: "/predictions", label: "Predictions", icon: Activity, keyHint: "P" },
      { to: "/incidents", label: "Incidents", icon: AlertTriangle, keyHint: "I" },
    ],
  },
  {
    label: "Workflow",
    items: [
      { to: "/compare", label: "Compare", icon: GitCompareArrows, keyHint: "C" },
      { to: "/integration", label: "API & SDK", icon: Code2, keyHint: "A" },
    ],
  },
];

const SHORTCUT_ROUTES: Record<string, string> = {
  o: "/",
  m: "/models",
  d: "/drift",
  p: "/predictions",
  i: "/incidents",
  c: "/compare",
  a: "/integration",
};

function ThemeSegmentedControl({
  theme,
  onChange,
  compact = false,
}: {
  theme: ThemeMode;
  onChange: (next: ThemeMode) => void;
  compact?: boolean;
}) {
  return (
    <div
      role="group"
      aria-label="Color theme"
      className="inline-flex items-center rounded-md border border-border bg-elevated/70 p-0.5"
    >
      <button
        type="button"
        onClick={() => onChange("light")}
        aria-pressed={theme === "light"}
        className={cn(
          "inline-flex items-center justify-center gap-1.5 rounded-[5px] font-medium",
          compact ? "px-2 py-1 text-[11px]" : "flex-1 px-2.5 py-1 text-[11.5px]",
          theme === "light"
            ? "bg-surface text-foreground shadow-sm"
            : "text-muted hover:text-foreground"
        )}
      >
        <Sun className="h-3.5 w-3.5" />
        Light
      </button>
      <button
        type="button"
        onClick={() => onChange("dark")}
        aria-pressed={theme === "dark"}
        className={cn(
          "inline-flex items-center justify-center gap-1.5 rounded-[5px] font-medium",
          compact ? "px-2 py-1 text-[11px]" : "flex-1 px-2.5 py-1 text-[11.5px]",
          theme === "dark"
            ? "bg-surface text-foreground shadow-sm"
            : "text-muted hover:text-foreground"
        )}
      >
        <Moon className="h-3.5 w-3.5" />
        Dark
      </button>
    </div>
  );
}

export function AppShell() {
  const { theme, setTheme } = useTheme();
  const navigate = useNavigate();
  const gPressedAt = useRef<number>(0);

  const { data: overview } = useQuery({
    queryKey: ["overview"],
    queryFn: api.getOverview,
    refetchInterval: 30000,
  });

  // Two-key navigation chords (g then o/m/d/p/i/c/a)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        !target ||
        target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.tagName === "SELECT" ||
        target.isContentEditable ||
        e.metaKey ||
        e.ctrlKey ||
        e.altKey
      ) {
        return;
      }
      const key = e.key.toLowerCase();
      const now = Date.now();
      if (key === "g") {
        gPressedAt.current = now;
        return;
      }
      if (now - gPressedAt.current < 900 && SHORTCUT_ROUTES[key]) {
        e.preventDefault();
        gPressedAt.current = 0;
        navigate(SHORTCUT_ROUTES[key]);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [navigate]);

  const openAlerts = overview?.kpis?.open_incidents ?? 0;
  const modelCount = overview?.kpis?.registered_models ?? 0;

  return (
    <div className="mw-grain min-h-screen bg-canvas text-foreground flex">
      {/* Left navigation */}
      <aside className="hidden md:flex md:w-[220px] shrink-0 flex-col border-r border-border bg-surface/85 backdrop-blur-sm">
        <div className="flex h-14 items-center gap-2.5 px-4">
          <svg viewBox="0 0 28 28" className="h-[18px] w-[18px] shrink-0" fill="none" aria-hidden="true">
            <path
              d="M3 18.5L9.2 11.2L14.5 16L21 7.8L25 10.2"
              stroke="rgb(var(--mw-accent))"
              strokeWidth="2.3"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
            <circle cx="21" cy="7.8" r="2.4" fill="#5EE0A8" />
          </svg>
          <span className="text-[14.5px] font-semibold tracking-tight text-foreground">
            ModelWatch
          </span>
        </div>

        <nav className="flex-1 px-2.5 pt-2 space-y-5" aria-label="Primary Navigation">
          {NAV_GROUPS.map((group) => (
            <div key={group.label}>
              <div className="px-2.5 pb-1.5 text-[10.5px] font-medium text-muted/75 tracking-wide">
                {group.label}
              </div>
              <div className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.end}
                      className={({ isActive }) =>
                        cn(
                          "group flex items-center justify-between rounded-md px-2.5 py-[7px] text-[13px]",
                          isActive
                            ? "bg-elevated text-foreground font-medium"
                            : "text-muted hover:text-foreground hover:bg-elevated/60"
                        )
                      }
                    >
                      <span className="flex items-center gap-2.5">
                        <Icon className="h-[15px] w-[15px] shrink-0 opacity-75 group-hover:opacity-100" />
                        {item.label}
                      </span>
                      {item.to === "/incidents" && openAlerts > 0 ? (
                        <span className="rounded-full bg-rose-500/15 px-1.5 py-px font-mono text-[10.5px] font-medium text-rose-400">
                          {openAlerts}
                        </span>
                      ) : (
                        <span className="hidden xl:inline font-mono text-[10px] text-muted/40 opacity-0 group-hover:opacity-100">
                          g {item.keyHint.toLowerCase()}
                        </span>
                      )}
                    </NavLink>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        {/* Status & Light/Dark segmented toggle */}
        <div className="border-t border-border/80 px-3 py-3 space-y-2.5">
          <div className="flex items-center justify-between px-1 text-[11.5px] text-muted">
            <span className="flex items-center gap-2">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              {IS_BROWSER_SANDBOX ? "Browser sandbox" : "Local API"}
            </span>
            <span className="font-mono text-[11px] tabular-nums">{modelCount} models</span>
          </div>

          <div className="flex w-full">
            <ThemeSegmentedControl theme={theme} onChange={setTheme} />
          </div>
        </div>
      </aside>

      {/* Main workspace */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Clean compact top utility bar with prominent Light/Dark switch */}
        <header className="sticky top-0 z-20 flex h-12 items-center justify-between border-b border-border/70 bg-canvas/85 backdrop-blur-md px-4 lg:px-10">
          <div className="flex items-center gap-2">
            <div className="flex md:hidden items-center gap-2">
              <svg viewBox="0 0 28 28" className="h-4 w-4" fill="none" aria-hidden="true">
                <path
                  d="M3 18.5L9.2 11.2L14.5 16L21 7.8L25 10.2"
                  stroke="rgb(var(--mw-accent))"
                  strokeWidth="2.3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
                <circle cx="21" cy="7.8" r="2.4" fill="#5EE0A8" />
              </svg>
              <span className="text-sm font-semibold">ModelWatch</span>
            </div>
            <span className="hidden md:inline-flex items-center gap-1.5 text-xs text-muted">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              {IS_BROWSER_SANDBOX ? "Interactive Sandbox" : "Connected to API"}
            </span>
          </div>

          <ThemeSegmentedControl theme={theme} onChange={setTheme} compact />
        </header>

        <div className="flex md:hidden gap-1 overflow-x-auto border-b border-border bg-surface px-3 py-2">
          {NAV_GROUPS.flatMap((g) => g.items).map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                cn(
                  "shrink-0 rounded-md px-2.5 py-1 text-xs font-medium",
                  isActive ? "bg-elevated text-foreground" : "text-muted"
                )
              }
            >
              {item.label}
            </NavLink>
          ))}
        </div>

        <main className="mw-page flex-1 px-5 py-6 lg:px-10 lg:py-7 max-w-[1380px] w-full mx-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
