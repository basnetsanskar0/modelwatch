import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

interface DistributionComparisonChartProps {
  baselineDist: Record<string, any>;
  currentDist: Record<string, any>;
  height?: number;
}

export function DistributionComparisonChart({
  baselineDist,
  currentDist,
  height = 220,
}: DistributionComparisonChartProps) {
  const isNum = baselineDist?.type === "numerical";
  let data: Array<{ label: string; baseline: number; current: number }> = [];

  if (isNum) {
    const bins: number[] = baselineDist?.bins || [];
    const baseProps: number[] = baselineDist?.proportions || [];
    const curProps: number[] = currentDist?.proportions || [];
    data = baseProps.map((bp, i) => {
      const lo = bins[i];
      const hi = bins[i + 1];
      const label =
        lo !== undefined && hi !== undefined
          ? `${lo.toFixed(1)}–${hi.toFixed(1)}`
          : `B${i + 1}`;
      return {
        label,
        baseline: Number((bp * 100).toFixed(2)),
        current: Number(((curProps[i] ?? 0) * 100).toFixed(2)),
      };
    });
  } else {
    const cats: string[] =
      currentDist?.categories || baselineDist?.categories || [];
    const baseProps: number[] = baselineDist?.proportions || [];
    const curProps: number[] = currentDist?.proportions || [];
    data = cats.map((cat, i) => ({
      label: cat,
      baseline: Number(((baseProps[i] ?? 0) * 100).toFixed(2)),
      current: Number(((curProps[i] ?? 0) * 100).toFixed(2)),
    }));
  }

  if (!data.length) {
    return (
      <div className="flex h-44 items-center justify-center text-xs text-muted">
        No distribution histogram data for this window yet.
      </div>
    );
  }

  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 8, left: -16, bottom: 4 }}>
          <CartesianGrid strokeDasharray="2 4" stroke="rgba(152,145,134,0.16)" vertical={false} />
          <XAxis
            dataKey="label"
            tick={{ fontSize: 10, fill: "#989186" }}
            axisLine={{ stroke: "rgba(152,145,134,0.22)" }}
            tickLine={false}
            interval={data.length > 7 ? 1 : 0}
          />
          <YAxis
            tick={{ fontSize: 10, fill: "#989186" }}
            axisLine={false}
            tickLine={false}
            unit="%"
          />
          <Tooltip
            contentStyle={{
              backgroundColor: "rgb(var(--mw-surface))",
              border: "1px solid rgb(var(--mw-border-strong))",
              borderRadius: "8px",
              fontSize: "11.5px",
              color: "rgb(var(--mw-fg))",
            }}
            formatter={(val: any) => [`${val}%`]}
          />
          <Bar dataKey="baseline" name="Baseline %" fill="#9B8AFB" fillOpacity={0.55} radius={[3, 3, 0, 0]} />
          <Bar dataKey="current" name="Production %" fill="#F2B84B" fillOpacity={0.92} radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
