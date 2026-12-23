import * as React from "react";
import { cn } from "@/lib/utils";

export function Panel({
  className,
  children,
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn(
        "rounded-lg border border-border bg-surface text-foreground",
        className
      )}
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
        "flex items-center justify-between gap-3 border-b border-border px-4 py-3",
        className
      )}
    >
      <div className="min-w-0">
        <h3 className="text-[13px] font-semibold tracking-tight text-foreground">
          {title}
        </h3>
        {subtitle && (
          <p className="mt-0.5 text-xs text-muted truncate">{subtitle}</p>
        )}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function StatusBadge({
  status,
  size = "sm",
}: {
  status: string;
  size?: "xs" | "sm";
}) {
  const s = (status || "unknown").toLowerCase();
  const styles: Record<string, string> = {
    healthy: "border-emerald-500/30 bg-emerald-500/10 text-emerald-400",
    ok: "border-emerald-500/30 bg-emerald-500/10 text-emerald-400",
    completed: "border-emerald-500/30 bg-emerald-500/10 text-emerald-400",
    resolved: "border-emerald-500/30 bg-emerald-500/10 text-emerald-400",
    active: "border-indigo-500/30 bg-indigo-500/10 text-indigo-400",
    warning: "border-amber-500/30 bg-amber-500/10 text-amber-400",
    acknowledged: "border-amber-500/30 bg-amber-500/10 text-amber-400",
    medium: "border-amber-500/30 bg-amber-500/10 text-amber-400",
    critical: "border-rose-500/30 bg-rose-500/10 text-rose-400",
    high: "border-rose-500/30 bg-rose-500/10 text-rose-400",
    open: "border-rose-500/30 bg-rose-500/10 text-rose-400",
    failed: "border-rose-500/30 bg-rose-500/10 text-rose-400",
    info: "border-sky-500/30 bg-sky-500/10 text-sky-400",
    low: "border-sky-500/30 bg-sky-500/10 text-sky-400",
    unavailable: "border-border-strong bg-elevated text-muted",
    insufficient_data: "border-border-strong bg-elevated text-muted",
    unknown: "border-border-strong bg-elevated text-muted",
    archived: "border-border-strong bg-elevated text-muted",
  };

  const dotStyles: Record<string, string> = {
    healthy: "bg-emerald-400",
    ok: "bg-emerald-400",
    completed: "bg-emerald-400",
    resolved: "bg-emerald-400",
    active: "bg-indigo-400",
    warning: "bg-amber-400",
    acknowledged: "bg-amber-400",
    medium: "bg-amber-400",
    critical: "bg-rose-400",
    high: "bg-rose-400",
    open: "bg-rose-400",
    failed: "bg-rose-400",
    info: "bg-sky-400",
    low: "bg-sky-400",
  };

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md border font-mono font-medium uppercase tracking-wider",
        size === "xs" ? "px-1.5 py-0.5 text-[10px]" : "px-2 py-0.5 text-[11px]",
        styles[s] || styles.unknown
      )}
    >
      <span
        className={cn("h-1.5 w-1.5 rounded-full", dotStyles[s] || "bg-muted")}
      />
      {s.replace(/_/g, " ")}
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
      "bg-accent text-white hover:bg-accent/90 border border-accent shadow-sm",
    secondary:
      "bg-elevated text-foreground hover:bg-elevated/80 border border-border-strong",
    ghost: "bg-transparent text-muted hover:text-foreground hover:bg-elevated/70 border border-transparent",
    danger:
      "bg-rose-500/15 text-rose-400 hover:bg-rose-500/25 border border-rose-500/30",
  };
  const sizes = {
    sm: "h-7 px-2.5 text-xs gap-1.5",
    md: "h-8 px-3 text-xs font-medium gap-1.5",
  };
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center rounded-md transition-colors disabled:opacity-50 disabled:cursor-not-allowed",
        variants[variant],
        sizes[size],
        className
      )}
      {...props}
    />
  );
}

export function Skeleton({ className }: { className?: string }) {
  return (
    <div
      className={cn("animate-pulse rounded-md bg-elevated/80", className)}
    />
  );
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
  const accentBar = {
    default: "bg-accent",
    healthy: "bg-emerald-500",
    warning: "bg-amber-500",
    critical: "bg-rose-500",
  }[accent || "default"];

  return (
    <Panel className="relative overflow-hidden p-4">
      <div className={cn("absolute left-0 top-0 bottom-0 w-[2px]", accentBar)} />
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-medium uppercase tracking-wider text-muted">
          {label}
        </span>
        {icon && <span className="text-muted">{icon}</span>}
      </div>
      <div className="mt-2 font-mono text-2xl font-semibold tracking-tight tabular-nums text-foreground">
        {value}
      </div>
      {subtext && <p className="mt-1 text-xs text-muted">{subtext}</p>}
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
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-border-strong bg-surface/50 px-6 py-10 text-center">
      <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg border border-border bg-elevated text-muted">
        {icon}
      </div>
      <h4 className="text-sm font-semibold text-foreground">{title}</h4>
      <p className="mt-1 max-w-md text-xs text-muted leading-relaxed">
        {description}
      </p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
