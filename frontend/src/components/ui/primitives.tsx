import * as React from "react";
import { cn } from "@/lib/utils";

export function Panel({
  className,
  children,
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn("rounded-lg border border-border bg-surface text-foreground", className)}
      {...props}
    >
      {children}
    </div>
  );
}

export function PanelHeader({
  title,
  subtitle,
  action,
  className,
}: {
  title: React.ReactNode;
  subtitle?: React.ReactNode;
  action?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex items-start justify-between gap-3 border-b border-border/70 px-4 py-3",
        className
      )}
    >
      <div className="min-w-0">
        <h3 className="text-[13px] font-medium text-foreground">{title}</h3>
        {subtitle && <p className="mt-0.5 text-xs leading-relaxed text-muted">{subtitle}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

const TONES: Record<string, { bg: string; text: string; dot: string }> = {
  good: { bg: "bg-emerald-500/10", text: "text-emerald-400", dot: "bg-emerald-400" },
  warn: { bg: "bg-amber-500/10", text: "text-amber-400", dot: "bg-amber-400" },
  bad: { bg: "bg-rose-500/10", text: "text-rose-400", dot: "bg-rose-400" },
  accent: { bg: "bg-indigo-500/10", text: "text-indigo-400", dot: "bg-indigo-400" },
  info: { bg: "bg-sky-500/10", text: "text-sky-400", dot: "bg-sky-400" },
  quiet: { bg: "bg-elevated", text: "text-muted", dot: "bg-muted/60" },
};

const STATUS_TONE: Record<string, keyof typeof TONES> = {
  healthy: "good",
  ok: "good",
  completed: "good",
  resolved: "good",
  active: "accent",
  warning: "warn",
  acknowledged: "warn",
  medium: "warn",
  critical: "bad",
  high: "bad",
  open: "bad",
  failed: "bad",
  info: "info",
  low: "info",
};

const STATUS_LABEL: Record<string, string> = {
  insufficient_data: "not enough data",
  unknown: "no data yet",
};

export function StatusBadge({ status, size = "sm" }: { status: string; size?: "xs" | "sm" }) {
  const s = (status || "unknown").toLowerCase();
  const tone = TONES[STATUS_TONE[s] || "quiet"];
  const label = STATUS_LABEL[s] || s.replace(/_/g, " ");
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 whitespace-nowrap rounded-full font-medium",
        size === "xs" ? "px-1.5 py-px text-[10.5px]" : "px-2 py-0.5 text-[11.5px]",
        tone.bg,
        tone.text
      )}
    >
      <span className={cn("h-1.5 w-1.5 rounded-full", tone.dot)} />
      {label}
    </span>
  );
}

export function Button({
  variant = "secondary",
  size = "md",
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "ghost" | "danger";
  size?: "sm" | "md";
}) {
  const variants = {
    primary:
      "bg-accent text-on-accent font-medium hover:brightness-110 active:brightness-95 shadow-[inset_0_1px_0_rgba(255,255,255,0.22)]",
    secondary: "bg-surface text-foreground border border-border-strong hover:bg-elevated",
    ghost: "bg-transparent text-muted hover:text-foreground hover:bg-elevated",
    danger: "bg-rose-500/12 text-rose-400 hover:bg-rose-500/20 border border-rose-500/25",
  };
  const sizes = {
    sm: "h-7 px-2.5 text-xs gap-1.5",
    md: "h-8 px-3 text-[12.5px] gap-1.5",
  };
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center rounded-md transition disabled:cursor-not-allowed disabled:opacity-50",
        variants[variant],
        sizes[size],
        className
      )}
      {...props}
    />
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cn("animate-pulse rounded-md bg-elevated", className)} />;
}

export function MetricTile({
  label,
  value,
  subtext,
  accent,
  icon,
}: {
  label: string;
  value: React.ReactNode;
  subtext?: string;
  accent?: "default" | "healthy" | "warning" | "critical";
  icon?: React.ReactNode;
}) {
  const dot = {
    default: "",
    healthy: "bg-emerald-400",
    warning: "bg-amber-400",
    critical: "bg-rose-400",
  }[accent || "default"];

  return (
    <Panel className="p-4">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-2 text-[12px] text-muted">
          {dot && <span className={cn("h-1.5 w-1.5 rounded-full", dot)} />}
          {label}
        </span>
        {icon && <span className="text-muted/60">{icon}</span>}
      </div>
      <div className="mt-2 text-[24px] font-semibold leading-none tracking-tight tabular-nums text-foreground">
        {value}
      </div>
      {subtext && <p className="mt-2 text-xs text-muted">{subtext}</p>}
    </Panel>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-border-strong px-6 py-12 text-center">
      <div className="mb-3 text-muted">{icon}</div>
      <h4 className="text-sm font-semibold tracking-tight text-foreground">{title}</h4>
      <p className="mt-1.5 max-w-md text-[13px] leading-relaxed text-muted">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
