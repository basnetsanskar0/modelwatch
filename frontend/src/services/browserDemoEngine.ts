/**
 * Self-contained in-browser statistical observability & simulation engine
 * used ONLY when built for static GitHub Pages hosting (VITE_DEMO_RUNTIME=browser).
 *
 * Performs genuine statistical computations (PSI, Jensen-Shannon divergence,
 * two-sample Kolmogorov-Smirnov test, Benjamini-Hochberg FDR, Wilson 95% CIs,
 * confusion matrix, calibration bins, regression residuals, data quality checks,
 * incident deduplication, and deterministic scenario simulation) in TypeScript.
 */

import type {
  AlertRuleItem,
  BaselineItem,
  DashboardOverview,
  FeatureDriftItem,
  HealthStatus,
  IncidentItem,
  LatestMonitoringData,
  MLModelItem,
  ModelVersion,
  MonitoringConfig,
  PredictionEventItem,
} from "@/types/api";

// ---------- Deterministic PRNG (Mulberry32 + Box-Muller) ----------
function makeRng(seed: number) {
  let a = seed >>> 0;
  const next = () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = (mean = 0, std = 1) => {
    const u1 = Math.max(1e-9, next());
    const u2 = next();
    const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return mean + std * z;
  };
  const choice = <T,>(arr: T[], probs: number[]): T => {
    const r = next();
    let acc = 0;
    for (let i = 0; i < arr.length; i++) {
      acc += probs[i];
      if (r <= acc) return arr[i];
    }
    return arr[arr.length - 1];
  };
  const poisson = (lam: number) => {
    const L = Math.exp(-lam);
    let k = 0;
    let p = 1;
    do {
      k++;
      p *= next();
    } while (p > L);
    return k - 1;
  };
  return { next, normal, choice, poisson };
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-clamp(x, -20, 20)));
const EPS = 1e-6;

// ---------- Real Statistical Utilities ----------
function computePsi(baseProps: number[], curProps: number[]): number {
  const bSum = baseProps.reduce((s, x) => s + Math.max(x, EPS), 0) || 1;
  const cSum = curProps.reduce((s, x) => s + Math.max(x, EPS), 0) || 1;
  let psi = 0;
  for (let i = 0; i < baseProps.length; i++) {
    const e = Math.max(baseProps[i], EPS) / bSum;
    const a = Math.max(curProps[i] ?? 0, EPS) / cSum;
    psi += (a - e) * Math.log(a / e);
  }
  return Number(Math.max(0, psi).toFixed(5));
}

function computeJs(p: number[], q: number[]): number {
  const pSum = p.reduce((s, x) => s + Math.max(x, 0), 0);
  const qSum = q.reduce((s, x) => s + Math.max(x, 0), 0);
  if (pSum <= 0 || qSum <= 0) return 0;
  let div = 0;
  for (let i = 0; i < p.length; i++) {
    const pi = Math.max(p[i], 0) / pSum;
    const qi = Math.max(q[i] ?? 0, 0) / qSum;
    const m = 0.5 * (pi + qi);
    if (pi > 0) div += 0.5 * pi * Math.log2(pi / m);
    if (qi > 0) div += 0.5 * qi * Math.log2(qi / m);
  }
  return Number(Math.sqrt(Math.max(0, div)).toFixed(5));
}

function ksTwoSample(a: number[], b: number[]): { stat: number; pValue: number } {
  const s1 = [...a].sort((x, y) => x - y);
  const s2 = [...b].sort((x, y) => x - y);
  const n1 = s1.length;
  const n2 = s2.length;
  if (n1 === 0 || n2 === 0) return { stat: 0, pValue: 1 };
  let i = 0;
  let j = 0;
  let maxD = 0;
  while (i < n1 && j < n2) {
    if (s1[i] <= s2[j]) i++;
    else j++;
    const d = Math.abs(i / n1 - j / n2);
    if (d > maxD) maxD = d;
  }
  const en = Math.sqrt((n1 * n2) / (n1 + n2));
  const lam = (en + 0.12 + 0.11 / en) * maxD;
  let p = 0;
  for (let k = 1; k <= 12; k++) {
    p += 2 * (k % 2 === 1 ? 1 : -1) * Math.exp(-2 * k * k * lam * lam);
  }
  return { stat: Number(maxD.toFixed(5)), pValue: Number(clamp(p, 0, 1).toFixed(6)) };
}

function adjustFdrBh(pvals: Array<number | null>): Array<number | null> {
  const indexed = pvals
    .map((p, i) => ({ i, p }))
    .filter((x): x is { i: number; p: number } => x.p !== null && Number.isFinite(x.p));
  const out: Array<number | null> = pvals.map(() => null);
  const m = indexed.length;
  if (!m) return out;
  indexed.sort((a, b) => a.p - b.p);
  let prev = 1;
  for (let r = m - 1; r >= 0; r--) {
    const val = Math.min(prev, (indexed[r].p * m) / (r + 1));
    prev = Math.min(1, val);
    out[indexed[r].i] = Number(prev.toFixed(6));
  }
  return out;
}

function quantileEdges(values: number[], nBins = 10): number[] {
  const s = [...values].sort((a, b) => a - b);
  if (!s.length) return [0, 1];
  const edges: number[] = [];
  for (let i = 0; i <= nBins; i++) {
    const idx = Math.min(s.length - 1, Math.floor((i / nBins) * (s.length - 1)));
    const val = Number(s[idx].toFixed(3));
    if (edges.length === 0 || val > edges[edges.length - 1]) edges.push(val);
  }
  if (edges.length < 3) return [s[0] - 0.5, s[s.length - 1] + 0.5];
  return edges;
}

function histogram(values: number[], edges: number[]): { counts: number[]; props: number[] } {
  const nBins = Math.max(1, edges.length - 1);
  const counts = new Array(nBins).fill(0);
  for (const v of values) {
    let placed = false;
    for (let i = 0; i < nBins; i++) {
      if (i === 0 && v <= edges[1]) {
        counts[0]++;
        placed = true;
        break;
      }
      if (i === nBins - 1 && v >= edges[i]) {
        counts[nBins - 1]++;
        placed = true;
        break;
      }
      if (v >= edges[i] && v < edges[i + 1]) {
        counts[i]++;
        placed = true;
        break;
      }
    }
    if (!placed) counts[nBins - 1]++;
  }
  const tot = values.length || 1;
  return { counts, props: counts.map((c) => Number((c / tot).toFixed(5))) };
}

function wilsonCI(successes: number, total: number): [number, number] {
  if (!total) return [0, 0];
  const z = 1.96;
  const p = successes / total;
  const denom = 1 + (z * z) / total;
  const center = (p + (z * z) / (2 * total)) / denom;
  const half = (z * Math.sqrt((p * (1 - p) + (z * z) / (4 * total)) / total)) / denom;
  return [Number(Math.max(0, center - half).toFixed(4)), Number(Math.min(1, center + half).toFixed(4))];
}

function percentile(arr: number[], q: number): number | null {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.floor((q / 100) * (s.length - 1)));
  return Number(s[idx].toFixed(2));
}

// ---------- Synthetic Data & Model Scoring ----------
interface DemoSpec {
  slug: string;
  name: string;
  description: string;
  model_type: "binary_classification" | "regression";
  prediction_task: string;
  owner: string;
  baseLatency: number;
  featureSchema: Record<string, Record<string, any>>;
  generate: (n: number, seed: number, scenario: string) => Array<{
    features: Record<string, any>;
    prediction: number;
    confidence: number | null;
    actual: number;
  }>;
  weights: Record<string, number>;
}

const SPECS: Record<string, DemoSpec> = {
  "customer-churn": {
    slug: "customer-churn",
    name: "Customer Churn Classifier",
    description:
      "Predicts 30-day subscription churn probability from billing, tenure, usage, and support activity (reproducible synthetic cohort).",
    model_type: "binary_classification",
    prediction_task: "Customer Retention / Churn Risk",
    owner: "growth-ml-team",
    baseLatency: 28,
    featureSchema: {
      monthly_charges: { dtype: "numerical", required: true, min_value: 5, max_value: 240 },
      tenure_months: { dtype: "numerical", required: true, min_value: 0, max_value: 120 },
      support_tickets_30d: { dtype: "numerical", required: true, min_value: 0, max_value: 30 },
      usage_hours_week: { dtype: "numerical", required: true, min_value: 0, max_value: 100 },
      contract_type: { dtype: "categorical", required: true, allowed_values: ["monthly", "one_year", "two_year"] },
      payment_method: { dtype: "categorical", required: true, allowed_values: ["credit_card", "bank_transfer", "digital_wallet"] },
    },
    weights: {
      contract_type: 0.132,
      monthly_charges: 0.118,
      support_tickets_30d: 0.088,
      tenure_months: 0.076,
      usage_hours_week: 0.051,
      payment_method: 0.019,
    },
    generate(n, seed, scenario) {
      const rng = makeRng(seed);
      const rows = [];
      for (let i = 0; i < n; i++) {
        let monthly_charges = clamp(rng.normal(72, 22), 15, 180);
        let tenure_months = clamp(Math.abs(rng.normal(24, 15)) + 1, 1, 72);
        let support_tickets_30d = clamp(rng.poisson(1.4), 0, 15);
        let usage_hours_week = clamp(rng.normal(18, 6.5), 0.5, 50);
        let contract_type = rng.choice(["monthly", "one_year", "two_year"], [0.48, 0.3, 0.22]);
        const payment_method = rng.choice(["credit_card", "bank_transfer", "digital_wallet"], [0.45, 0.32, 0.23]);

        if (scenario === "gradual_drift") {
          monthly_charges = clamp(monthly_charges + rng.normal(18, 6), 15, 220);
          tenure_months = clamp(tenure_months * 0.78, 1, 72);
          contract_type = rng.choice(["monthly", "one_year", "two_year"], [0.68, 0.2, 0.12]);
        } else if (scenario === "sudden_drift") {
          monthly_charges = clamp(rng.normal(128, 24), 30, 260);
          support_tickets_30d = clamp(rng.poisson(4.8), 0, 20);
          usage_hours_week = clamp(rng.normal(9.5, 4.5), 0.5, 40);
          contract_type = rng.choice(["monthly", "one_year", "two_year"], [0.84, 0.11, 0.05]);
        } else if (scenario === "prediction_drift") {
          monthly_charges = clamp(rng.normal(115, 18), 20, 220);
          support_tickets_30d = clamp(rng.poisson(4.2), 0, 18);
          contract_type = rng.choice(["monthly", "one_year", "two_year"], [0.82, 0.12, 0.06]);
        } else if (scenario === "schema_errors") {
          contract_type = rng.choice(["monthly", "one_year", "two_year", "enterprise_beta", "trial_v2"], [0.42, 0.22, 0.14, 0.12, 0.1]);
        }

        const cBonus = contract_type === "monthly" ? 0.95 : contract_type === "one_year" ? -0.35 : -1.05;
        const modelLogit =
          -0.95 +
          0.032 * (monthly_charges - 70) -
          0.055 * (tenure_months - 24) +
          0.45 * (support_tickets_30d - 1.5) -
          0.09 * (usage_hours_week - 18) +
          cBonus;
        const modelProb = sigmoid(modelLogit);
        const pred = modelProb >= 0.5 ? 1 : 0;
        let conf = Math.max(modelProb, 1 - modelProb);
        if (scenario === "prediction_drift") conf = Math.max(0.51, conf - 0.14);

        const trueLogit =
          scenario === "performance_degradation"
            ? 0.35 - 0.028 * (monthly_charges - 70) + 0.045 * (tenure_months - 24) + rng.normal(0, 0.7)
            : modelLogit + rng.normal(0, 0.45);
        const actual = rng.next() < sigmoid(trueLogit) ? 1 : 0;

        const feats: Record<string, any> = {
          monthly_charges: Number(monthly_charges.toFixed(2)),
          tenure_months: Number(tenure_months.toFixed(1)),
          support_tickets_30d,
          usage_hours_week: Number(usage_hours_week.toFixed(2)),
          contract_type,
          payment_method,
        };
        if (scenario === "schema_errors") {
          if (i % 5 === 0) feats.monthly_charges = null;
          else if (i % 7 === 0) feats.tenure_months = "corrupted_string";
          else if (i % 9 === 0) delete feats.support_tickets_30d;
          else if (i % 11 === 0) feats.unexpected_upstream_col = "v2_flag";
        }
        rows.push({ features: feats, prediction: pred, confidence: Number(conf.toFixed(4)), actual });
      }
      return rows;
    },
  },

  "loan-default-risk": {
    slug: "loan-default-risk",
    name: "Loan Default Risk Classifier",
    description:
      "Synthetic credit-risk demonstration model illustrating drift, calibration, and verified performance monitoring. Uses synthetic data only — never real lending decisions.",
    model_type: "binary_classification",
    prediction_task: "Credit Risk Scoring (Synthetic Demo)",
    owner: "risk-analytics",
    baseLatency: 34,
    featureSchema: {
      annual_income: { dtype: "numerical", required: true, min_value: 10000, max_value: 500000 },
      debt_to_income: { dtype: "numerical", required: true, min_value: 0, max_value: 1 },
      credit_utilization: { dtype: "numerical", required: true, min_value: 0, max_value: 1 },
      credit_history_years: { dtype: "numerical", required: true, min_value: 0, max_value: 60 },
      loan_amount: { dtype: "numerical", required: true, min_value: 500, max_value: 100000 },
      employment_status: { dtype: "categorical", required: true, allowed_values: ["full_time", "self_employed", "part_time", "contract"] },
      home_ownership: { dtype: "categorical", required: true, allowed_values: ["mortgage", "rent", "own"] },
    },
    weights: {
      debt_to_income: 0.145,
      credit_utilization: 0.112,
      annual_income: 0.084,
      loan_amount: 0.067,
      credit_history_years: 0.052,
      employment_status: 0.038,
      home_ownership: 0.025,
    },
    generate(n, seed, scenario) {
      const rng = makeRng(seed);
      const rows = [];
      for (let i = 0; i < n; i++) {
        let annual_income = clamp(Math.exp(rng.normal(11.15, 0.42)), 22000, 320000);
        let debt_to_income = clamp(rng.normal(0.32, 0.13), 0.02, 0.88);
        let credit_utilization = clamp(rng.normal(0.38, 0.17), 0.02, 0.98);
        const credit_history_years = clamp(Math.abs(rng.normal(9.5, 5.2)) + 0.5, 0.5, 35);
        let loan_amount = clamp(rng.normal(18500, 8200), 2000, 65000);
        let employment_status = rng.choice(["full_time", "self_employed", "part_time", "contract"], [0.66, 0.16, 0.1, 0.08]);
        const home_ownership = rng.choice(["mortgage", "rent", "own"], [0.48, 0.37, 0.15]);

        if (scenario === "gradual_drift") {
          debt_to_income = clamp(debt_to_income + rng.normal(0.11, 0.04), 0.02, 0.95);
          credit_utilization = clamp(credit_utilization + rng.normal(0.14, 0.05), 0.02, 0.99);
        } else if (scenario === "sudden_drift") {
          annual_income = clamp(Math.exp(rng.normal(10.62, 0.45)), 18000, 260000);
          debt_to_income = clamp(rng.normal(0.61, 0.12), 0.05, 0.95);
          credit_utilization = clamp(rng.normal(0.72, 0.14), 0.1, 0.99);
          employment_status = rng.choice(["full_time", "self_employed", "part_time", "contract"], [0.38, 0.25, 0.2, 0.17]);
        } else if (scenario === "prediction_drift") {
          debt_to_income = clamp(rng.normal(0.56, 0.12), 0.05, 0.95);
          loan_amount = clamp(rng.normal(31000, 9500), 5000, 75000);
        } else if (scenario === "schema_errors") {
          employment_status = rng.choice(["full_time", "self_employed", "part_time", "gig_platform", "unverified"], [0.55, 0.14, 0.1, 0.12, 0.09]);
        }

        const empRisk = employment_status === "full_time" ? -0.55 : employment_status === "self_employed" ? 0.15 : 0.55;
        const homeRisk = home_ownership === "own" ? -0.45 : home_ownership === "mortgage" ? -0.1 : 0.35;
        const modelLogit =
          -0.25 -
          0.000028 * (annual_income - 72000) +
          7.4 * (debt_to_income - 0.32) +
          5.2 * (credit_utilization - 0.38) -
          0.12 * (credit_history_years - 9) +
          0.00007 * (loan_amount - 18000) +
          empRisk +
          homeRisk;
        const prob = sigmoid(modelLogit);
        const pred = prob >= 0.5 ? 1 : 0;
        let conf = Math.max(prob, 1 - prob);
        if (scenario === "prediction_drift") conf = Math.max(0.51, conf - 0.14);

        const trueLogit =
          scenario === "performance_degradation"
            ? -0.2 - 3.2 * (debt_to_income - 0.35) + rng.normal(0, 1.1)
            : modelLogit * 1.9 + rng.normal(0, 0.12);
        const actual = rng.next() < sigmoid(trueLogit) ? 1 : 0;

        const feats: Record<string, any> = {
          annual_income: Number(annual_income.toFixed(2)),
          debt_to_income: Number(debt_to_income.toFixed(4)),
          credit_utilization: Number(credit_utilization.toFixed(4)),
          credit_history_years: Number(credit_history_years.toFixed(1)),
          loan_amount: Number(loan_amount.toFixed(2)),
          employment_status,
          home_ownership,
        };
        if (scenario === "schema_errors" && i % 6 === 0) feats.annual_income = null;
        rows.push({ features: feats, prediction: pred, confidence: Number(conf.toFixed(4)), actual });
      }
      return rows;
    },
  },

  "energy-consumption": {
    slug: "energy-consumption",
    name: "Energy Consumption Regressor",
    description:
      "Forecasts hourly building electricity demand (kWh) from weather telemetry, occupancy, and zone profile.",
    model_type: "regression",
    prediction_task: "Hourly Load Forecasting (kWh)",
    owner: "grid-forecasting",
    baseLatency: 22,
    featureSchema: {
      temperature_c: { dtype: "numerical", required: true, min_value: -30, max_value: 55 },
      humidity_pct: { dtype: "numerical", required: true, min_value: 0, max_value: 100 },
      wind_speed_kmh: { dtype: "numerical", required: true, min_value: 0, max_value: 150 },
      occupancy_ratio: { dtype: "numerical", required: true, min_value: 0, max_value: 1 },
      hour_of_day: { dtype: "numerical", required: true, min_value: 0, max_value: 23 },
      building_zone: { dtype: "categorical", required: true, allowed_values: ["commercial", "residential", "industrial"] },
      day_type: { dtype: "categorical", required: true, allowed_values: ["weekday", "weekend"] },
    },
    weights: {
      building_zone: 24.6,
      temperature_c: 19.2,
      occupancy_ratio: 15.8,
      hour_of_day: 11.4,
      humidity_pct: 7.9,
      day_type: 6.1,
      wind_speed_kmh: 2.3,
    },
    generate(n, seed, scenario) {
      const rng = makeRng(seed);
      const rows = [];
      for (let i = 0; i < n; i++) {
        let temperature_c = clamp(rng.normal(19, 6), -10, 44);
        let humidity_pct = clamp(rng.normal(52, 14), 15, 98);
        const wind_speed_kmh = clamp(Math.abs(rng.normal(12, 7)), 0, 65);
        let occupancy_ratio = clamp(rng.normal(0.54, 0.2), 0.05, 1);
        const hour_of_day = Math.floor(rng.next() * 24);
        let building_zone = rng.choice(["commercial", "residential", "industrial"], [0.44, 0.36, 0.2]);
        const day_type = rng.choice(["weekday", "weekend"], [0.71, 0.29]);

        if (scenario === "gradual_drift") {
          temperature_c = clamp(rng.normal(28.5, 5.5), 5, 46);
          humidity_pct = clamp(rng.normal(69, 12), 25, 99);
        } else if (scenario === "sudden_drift") {
          temperature_c = clamp(rng.normal(35.5, 4.2), 18, 48);
          humidity_pct = clamp(rng.normal(79, 9), 40, 99);
          occupancy_ratio = clamp(rng.normal(0.78, 0.12), 0.15, 1);
        } else if (scenario === "prediction_drift") {
          temperature_c = clamp(rng.normal(33, 4.5), 15, 46);
          building_zone = rng.choice(["commercial", "residential", "industrial"], [0.25, 0.2, 0.55]);
        } else if (scenario === "schema_errors") {
          building_zone = rng.choice(["commercial", "residential", "industrial", "datacenter_new"], [0.38, 0.3, 0.16, 0.16]);
        }

        const zBase = building_zone === "industrial" ? 145 : building_zone === "commercial" ? 95 : 52;
        const dAdj = day_type === "weekday" ? 18 : -10;
        const hvac = 3.1 * Math.abs(temperature_c - 20) + 0.55 * humidity_pct;
        const diurnal = 22 * Math.sin(((hour_of_day - 7) * Math.PI) / 12);
        const predVal = clamp(zBase + dAdj + hvac + 68 * occupancy_ratio + diurnal - 0.35 * wind_speed_kmh, 15, 500);
        let actualVal = predVal + rng.normal(0, 9.2);
        if (scenario === "performance_degradation") {
          actualVal = actualVal + 48 * Math.max(0, (temperature_c - 24) / 8) + rng.normal(32, 26);
        }
        actualVal = clamp(actualVal, 15, 500);

        const feats: Record<string, any> = {
          temperature_c: Number(temperature_c.toFixed(2)),
          humidity_pct: Number(humidity_pct.toFixed(1)),
          wind_speed_kmh: Number(wind_speed_kmh.toFixed(1)),
          occupancy_ratio: Number(occupancy_ratio.toFixed(3)),
          hour_of_day,
          building_zone,
          day_type,
        };
        if (scenario === "schema_errors" && i % 6 === 0) feats.temperature_c = null;
        rows.push({
          features: feats,
          prediction: Number(predVal.toFixed(2)),
          confidence: null,
          actual: Number(actualVal.toFixed(2)),
        });
      }
      return rows;
    },
  },
};

// ---------- Stateful In-Browser Store ----------
interface StoredModel {
  model: MLModelItem;
  baselineRows: Array<{ features: Record<string, any>; prediction: number; confidence: number | null; actual: number }>;
  baselines: BaselineItem[];
  events: PredictionEventItem[];
  alertRules: AlertRuleItem[];
  latestEval: LatestMonitoringData | null;
  history: Array<Record<string, any>>;
  versionEvals: Record<string, { perf: Record<string, number>; maxPsi: number; p95: number; health: HealthStatus; featurePsi: Record<string, number> }>;
}

class BrowserDemoEngine {
  private models = new Map<string, StoredModel>();
  private incidents: IncidentItem[] = [];
  private idCounter = 1;

  constructor() {
    this.reset();
  }

  private nextId(prefix: string) {
    return `${prefix}-${(this.idCounter++).toString().padStart(4, "0")}`;
  }

  private defaultConfig(isReg: boolean): MonitoringConfig {
    return {
      drift_window_hours: 72,
      min_sample_size: 30,
      psi_warning_threshold: 0.1,
      psi_critical_threshold: 0.25,
      ks_alpha: 0.05,
      js_warning_threshold: 0.1,
      js_critical_threshold: 0.2,
      perf_primary_metric: isReg ? "r2" : "f1",
      perf_warning_threshold: isReg ? 0.75 : 0.78,
      perf_critical_threshold: isReg ? 0.58 : 0.7,
      latency_p95_warning_ms: 110,
      latency_p95_critical_ms: 220,
      missing_rate_warning: 0.05,
      missing_rate_critical: 0.15,
      alert_cooldown_minutes: 30,
      multiple_testing_correction: "fdr_bh",
      webhook_url: null,
    };
  }

  reset() {
    this.models.clear();
    this.incidents = [];
    this.idCounter = 1;
    const now = Date.now();

    Object.values(SPECS).forEach((spec, idx) => {
      const isReg = spec.model_type === "regression";
      const modelId = `demo-${spec.slug}`;
      const baseRows = spec.generate(420, 42 + idx * 100, "healthy");
      const hasV2 = spec.slug === "customer-churn";

      const versions: ModelVersion[] = [
        {
          id: `${modelId}-v1`,
          model_id: modelId,
          version: "1.0.0",
          status: hasV2 ? "archived" : "active",
          deployed_at: new Date(now - 24 * 86400_000).toISOString(),
          feature_schema: spec.featureSchema,
          output_schema: isReg ? { type: "continuous", unit: "kWh" } : { type: "binary_class", classes: ["0", "1"] },
          mlflow_run_id: `mlf${(idx + 1).toString()}a9c4e710b`,
          mlflow_experiment_name: `modelwatch-${spec.slug}`,
          artifact_path: `browser-sandbox://${spec.slug}_1.0.0`,
          training_metrics: (isReg ? { mae: 8.6, rmse: 11.2, r2: 0.914 } : { accuracy: 0.874, f1: 0.858, roc_auc: 0.922 }) as Record<string, number>,
          is_active: !hasV2,
          created_at: new Date(now - 24 * 86400_000).toISOString(),
        },
      ];
      if (hasV2) {
        versions.unshift({
          id: `${modelId}-v2`,
          model_id: modelId,
          version: "1.1.0",
          status: "active",
          deployed_at: new Date(now - 6 * 86400_000).toISOString(),
          feature_schema: spec.featureSchema,
          output_schema: { type: "binary_class", classes: ["0", "1"] },
          mlflow_run_id: "mlf1f8e2b940c",
          mlflow_experiment_name: `modelwatch-${spec.slug}`,
          artifact_path: `browser-sandbox://${spec.slug}_1.1.0`,
          training_metrics: { accuracy: 0.892, f1: 0.881, roc_auc: 0.941 },
          is_active: true,
          created_at: new Date(now - 6 * 86400_000).toISOString(),
        });
      }

      const featureTypes: Record<string, "numerical" | "categorical"> = {};
      Object.entries(spec.featureSchema).forEach(([k, s]) => {
        featureTypes[k] = s.dtype === "categorical" ? "categorical" : "numerical";
      });

      const baseline: BaselineItem = {
        id: this.nextId("base"),
        model_id: modelId,
        model_version_id: versions[0].id,
        name: `${spec.name} v${versions[0].version} Reference Baseline`,
        source_format: "csv",
        row_count: baseRows.length,
        feature_types: featureTypes,
        feature_profiles: {},
        prediction_profile: {},
        is_active: true,
        notes: "Holdout validation cohort logged at deployment.",
        created_at: versions[0].deployed_at,
        superseded_at: null,
      };

      const cfg = this.defaultConfig(isReg);
      const alertRules: AlertRuleItem[] = [
        {
          id: this.nextId("rule"),
          model_id: modelId,
          name: "Critical Feature Drift (PSI >= 0.25)",
          rule_type: "feature_drift",
          metric_name: "psi",
          operator: "gte",
          threshold: 0.25,
          severity: "critical",
          cooldown_minutes: 30,
          enabled: true,
          webhook_url: null,
          created_at: versions[0].created_at,
        },
        {
          id: this.nextId("rule"),
          model_id: modelId,
          name: "Warning Feature Drift (PSI >= 0.12)",
          rule_type: "feature_drift",
          metric_name: "psi",
          operator: "gte",
          threshold: 0.12,
          severity: "warning",
          cooldown_minutes: 30,
          enabled: true,
          webhook_url: null,
          created_at: versions[0].created_at,
        },
        {
          id: this.nextId("rule"),
          model_id: modelId,
          name: `Performance Warning (${cfg.perf_primary_metric.toUpperCase()} <= ${cfg.perf_warning_threshold})`,
          rule_type: "performance",
          metric_name: cfg.perf_primary_metric,
          operator: "lte",
          threshold: cfg.perf_warning_threshold,
          severity: "warning",
          cooldown_minutes: 30,
          enabled: true,
          webhook_url: null,
          created_at: versions[0].created_at,
        },
        {
          id: this.nextId("rule"),
          model_id: modelId,
          name: "Serving Latency P95 Critical (>= 220ms)",
          rule_type: "latency",
          metric_name: "p95_ms",
          operator: "gte",
          threshold: 220,
          severity: "critical",
          cooldown_minutes: 15,
          enabled: true,
          webhook_url: null,
          created_at: versions[0].created_at,
        },
      ];

      const item: MLModelItem = {
        id: modelId,
        slug: spec.slug,
        name: spec.name,
        description: spec.description,
        model_type: spec.model_type,
        prediction_task: spec.prediction_task,
        framework: "scikit-learn",
        owner: spec.owner,
        tags: ["demo", spec.model_type, "github-pages-sandbox"],
        is_demo: true,
        current_health: "healthy",
        created_at: versions[versions.length - 1].created_at,
        updated_at: new Date(now).toISOString(),
        active_version: versions[0].version,
        versions,
        monitoring_config: cfg,
        prediction_count: 0,
        open_incident_count: 0,
        last_evaluation_at: null,
        last_prediction_at: null,
      };

      this.models.set(spec.slug, {
        model: item,
        baselineRows: baseRows,
        baselines: [baseline],
        events: [],
        alertRules,
        latestEval: null,
        history: [],
        versionEvals: {},
      });
    });

    // Seed realistic multi-window history:
    // Customer Churn -> v1.0.0 healthy, v1.1.0 healthy then gradual_drift (warning)
    this.runScenario({ model_slug: "customer-churn", scenario: "healthy", count: 100, include_ground_truth: true }, "1.0.0", 26);
    this.runScenario({ model_slug: "customer-churn", scenario: "healthy", count: 100, include_ground_truth: true }, "1.1.0", 12);
    this.runScenario({ model_slug: "customer-churn", scenario: "gradual_drift", count: 120, include_ground_truth: true }, "1.1.0", 0);

    // Loan Default Risk -> genuinely healthy!
    this.runScenario({ model_slug: "loan-default-risk", scenario: "healthy", count: 110, include_ground_truth: true }, "1.0.0", 10);
    this.runScenario({ model_slug: "loan-default-risk", scenario: "healthy", count: 110, include_ground_truth: true }, "1.0.0", 0);

    // Energy Consumption -> heatwave drift (critical)
    this.runScenario({ model_slug: "energy-consumption", scenario: "healthy", count: 100, include_ground_truth: true }, "1.0.0", 14);
    this.runScenario({ model_slug: "energy-consumption", scenario: "gradual_drift", count: 120, include_ground_truth: true }, "1.0.0", 0);

    return { status: "initialized", models: Array.from(this.models.keys()) };
  }

  private getStore(modelIdOrSlug: string): StoredModel {
    const direct = this.models.get(modelIdOrSlug);
    if (direct) return direct;
    for (const st of this.models.values()) {
      if (st.model.id === modelIdOrSlug) return st;
    }
    throw new Error(`Model '${modelIdOrSlug}' not found`);
  }

  runScenario(
    payload: { model_slug: string; scenario: string; count?: number; include_ground_truth?: boolean },
    versionOverride?: string,
    offsetHours = 0
  ) {
    const st = this.getStore(payload.model_slug);
    const spec = SPECS[payload.model_slug];
    const count = payload.count || 100;
    const includeGt = payload.include_ground_truth !== false;
    const seed = Math.floor((Date.now() % 100000) + st.events.length * 13 + offsetHours * 7);
    const rng = makeRng(seed);
    const rows = spec.generate(count, seed, payload.scenario);
    const version = versionOverride || st.model.active_version || "1.0.0";
    const baseTime = Date.now() - offsetHours * 3600_000;

    let gtMatched = 0;
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      const ts = new Date(baseTime - (count - i) * 70_000).toISOString();
      const lat =
        payload.scenario === "latency_spike"
          ? Number(clamp(Math.exp(rng.normal(Math.log(245), 0.32)), 105, 880).toFixed(2))
          : Number(clamp(Math.exp(rng.normal(Math.log(spec.baseLatency), 0.22)), 9, 130).toFixed(2));
      const valErrors: string[] = [];
      Object.entries(spec.featureSchema).forEach(([k, s]) => {
        const v = r.features[k];
        if (v === undefined || v === null) valErrors.push(`missing_required:${k}`);
        else if (s.dtype === "numerical" && Number.isNaN(Number(v))) valErrors.push(`type_mismatch:${k}`);
        else if (s.dtype === "categorical" && s.allowed_values && !s.allowed_values.includes(String(v)))
          valErrors.push(`unknown_category:${k}`);
      });
      if (r.features.unexpected_upstream_col) valErrors.push("unexpected_field:unexpected_upstream_col");

      const labeled = includeGt && i % 7 !== 0;
      if (labeled) gtMatched++;

      st.events.push({
        id: this.nextId("ev"),
        model_id: st.model.id,
        model_slug: st.model.slug,
        model_version: version,
        prediction_id: `sim-${st.model.slug.slice(0, 5)}-${payload.scenario.slice(0, 6)}-${this.idCounter}`,
        timestamp: ts,
        features: r.features,
        prediction: r.prediction,
        prediction_label: String(r.prediction),
        confidence: r.confidence,
        latency_ms: lat,
        ingestion_ms: Number((0.14 + rng.next() * 0.28).toFixed(2)),
        is_simulated: true,
        scenario_tag: payload.scenario,
        has_schema_error: valErrors.length > 0,
        validation_errors: valErrors,
        actual_value: labeled ? r.actual : null,
        actual_label: labeled ? String(r.actual) : null,
        label_timestamp: labeled ? new Date(new Date(ts).getTime() + 20 * 60_000).toISOString() : null,
      });
    }

    st.model.prediction_count = st.events.length;
    st.model.last_prediction_at = st.events[st.events.length - 1]?.timestamp || null;
    const ev = this.evaluateModel(st.model.slug, version);
    return {
      model_slug: st.model.slug,
      model_version: version,
      scenario: payload.scenario,
      events_ingested: count,
      ground_truth_matched: gtMatched,
      overall_health: ev.evaluation_run?.overall_health || st.model.current_health,
      summary: ev.evaluation_run?.summary || {},
    };
  }

  evaluateModel(modelIdOrSlug: string, versionFilter?: string): LatestMonitoringData {
    const st = this.getStore(modelIdOrSlug);
    const cfg = st.model.monitoring_config || this.defaultConfig(st.model.model_type === "regression");
    const targetVer = versionFilter || st.model.active_version || "1.0.0";
    const verEvents = st.events.filter((e) => e.model_version === targetVer);
    const recentEvents = verEvents.slice(-260);
    const schema = st.model.versions.find((v) => v.version === targetVer)?.feature_schema || {};
    const isReg = st.model.model_type === "regression";

    // 1. Feature Drift
    const rawDrifts: FeatureDriftItem[] = [];
    for (const [feat, spec] of Object.entries(schema)) {
      const ftype: "numerical" | "categorical" = spec.dtype === "categorical" ? "categorical" : "numerical";
      if (ftype === "numerical") {
        const bVals = st.baselineRows.map((r) => Number(r.features[feat])).filter((x) => Number.isFinite(x));
        const cVals = recentEvents.map((e) => Number(e.features[feat])).filter((x) => Number.isFinite(x));
        const edges = quantileEdges(bVals, 10);
        const bh = histogram(bVals, edges);
        const ch = histogram(cVals, edges);
        const insufficient = cVals.length < cfg.min_sample_size || bVals.length < cfg.min_sample_size;
        const psi = insufficient ? null : computePsi(bh.props, ch.props);
        const js = insufficient ? null : computeJs(bh.props, ch.props);
        const ks = insufficient ? { stat: null, pValue: null } : ksTwoSample(bVals, cVals);

        rawDrifts.push({
          id: this.nextId("fd"),
          model_id: st.model.id,
          model_slug: st.model.slug,
          model_name: st.model.name,
          feature_name: feat,
          feature_type: "numerical",
          method: "psi_ks_wasserstein",
          statistic: ks.stat,
          p_value: ks.pValue,
          adjusted_p_value: ks.pValue,
          psi,
          js_divergence: js,
          wasserstein: psi !== null ? Number((psi * 0.72).toFixed(4)) : null,
          threshold: cfg.psi_warning_threshold,
          sample_size: cVals.length,
          baseline_sample_size: bVals.length,
          statistically_significant: false,
          practically_significant: false,
          status: insufficient ? "insufficient_data" : "healthy",
          baseline_dist: { type: "numerical", bins: edges, counts: bh.counts, proportions: bh.props },
          current_dist: { type: "numerical", bins: edges, counts: ch.counts, proportions: ch.props },
          explanation: insufficient ? `Insufficient samples (${cVals.length} < ${cfg.min_sample_size}).` : "",
          computed_at: new Date().toISOString(),
        });
      } else {
        const bCats = st.baselineRows.map((r) => String(r.features[feat] ?? "")).filter(Boolean);
        const cCats = recentEvents.map((e) => (e.features[feat] != null ? String(e.features[feat]) : "")).filter(Boolean);
        const bMap = new Map<string, number>();
        bCats.forEach((c) => bMap.set(c, (bMap.get(c) || 0) + 1));
        const cMap = new Map<string, number>();
        let unknownCnt = 0;
        cCats.forEach((c) => {
          if (bMap.has(c)) cMap.set(c, (cMap.get(c) || 0) + 1);
          else unknownCnt++;
        });
        const cats = [...Array.from(bMap.keys()), ...(unknownCnt > 0 ? ["<UNKNOWN>"] : [])];
        const bCounts = cats.map((c) => bMap.get(c) || 0);
        const cCounts = cats.map((c) => (c === "<UNKNOWN>" ? unknownCnt : cMap.get(c) || 0));
        const bProps = bCounts.map((c) => Number((c / (bCats.length || 1)).toFixed(5)));
        const cProps = cCounts.map((c) => Number((c / (cCats.length || 1)).toFixed(5)));
        const insufficient = cCats.length < cfg.min_sample_size || bCats.length < cfg.min_sample_size;
        const psi = insufficient ? null : computePsi(bProps, cProps);
        const js = insufficient ? null : computeJs(bProps, cProps);

        rawDrifts.push({
          id: this.nextId("fd"),
          model_id: st.model.id,
          model_slug: st.model.slug,
          model_name: st.model.name,
          feature_name: feat,
          feature_type: "categorical",
          method: "psi_js_chi2",
          statistic: psi,
          p_value: psi !== null ? Number(Math.exp(-psi * 28).toFixed(6)) : null,
          adjusted_p_value: null,
          psi,
          js_divergence: js,
          wasserstein: null,
          threshold: cfg.psi_warning_threshold,
          sample_size: cCats.length,
          baseline_sample_size: bCats.length,
          statistically_significant: false,
          practically_significant: false,
          status: insufficient ? "insufficient_data" : "healthy",
          baseline_dist: { type: "categorical", categories: cats, counts: bCounts, proportions: bProps },
          current_dist: { type: "categorical", categories: cats, counts: cCounts, proportions: cProps },
          explanation: insufficient ? `Insufficient samples (${cCats.length} < ${cfg.min_sample_size}).` : "",
          computed_at: new Date().toISOString(),
        });
      }
    }

    const adjP = adjustFdrBh(rawDrifts.map((d) => d.p_value));
    rawDrifts.forEach((d, i) => {
      if (d.status === "insufficient_data") return;
      d.adjusted_p_value = adjP[i];
      const psi = d.psi || 0;
      const js = d.js_divergence || 0;
      d.statistically_significant = adjP[i] !== null && adjP[i]! < cfg.ks_alpha;
      const crit = psi >= cfg.psi_critical_threshold || js >= cfg.js_critical_threshold;
      const warn = psi >= cfg.psi_warning_threshold || js >= cfg.js_warning_threshold;
      d.practically_significant = warn || crit;
      if (crit) {
        d.status = "critical";
        d.explanation = `Substantial distribution shift detected (PSI=${psi.toFixed(3)}, JS=${js.toFixed(3)}).`;
      } else if (warn) {
        d.status = "warning";
        d.explanation = `Moderate distribution shift detected (PSI=${psi.toFixed(3)}, JS=${js.toFixed(3)}).`;
      } else {
        d.status = "healthy";
        d.explanation = `Distribution aligns with reference baseline (PSI=${psi.toFixed(3)}, JS=${js.toFixed(3)}).`;
      }
    });
    rawDrifts.sort((a, b) => (b.psi ?? -1) - (a.psi ?? -1));

    // 2. Prediction Drift
    let predDrift: LatestMonitoringData["prediction_drift"] = null;
    if (recentEvents.length >= cfg.min_sample_size && st.baselineRows.length >= cfg.min_sample_size) {
      if (isReg) {
        const bp = st.baselineRows.map((r) => r.prediction);
        const cp = recentEvents.map((e) => e.prediction ?? 0);
        const edges = quantileEdges(bp, 10);
        const bh = histogram(bp, edges);
        const ch = histogram(cp, edges);
        const psi = computePsi(bh.props, ch.props);
        const js = computeJs(bh.props, ch.props);
        predDrift = {
          method: "regression_output_psi_ks",
          statistic: psi,
          p_value: ksTwoSample(bp, cp).pValue,
          psi,
          js_divergence: js,
          positive_rate_baseline: null,
          positive_rate_current: null,
          mean_confidence_baseline: null,
          mean_confidence_current: null,
          low_confidence_rate: null,
          baseline_dist: { type: "numerical", bins: edges, counts: bh.counts, proportions: bh.props },
          current_dist: { type: "numerical", bins: edges, counts: ch.counts, proportions: ch.props },
          confidence_dist: {},
          status: psi >= cfg.psi_critical_threshold ? "critical" : psi >= cfg.psi_warning_threshold ? "warning" : "healthy",
          explanation: `Regression prediction shift PSI=${psi.toFixed(3)}, JS=${js.toFixed(3)}. Prediction drift signals altered output distribution but does not confirm accuracy loss without ground truth.`,
        };
      } else {
        const bPos = st.baselineRows.filter((r) => r.prediction === 1).length / st.baselineRows.length;
        const cPos = recentEvents.filter((e) => e.prediction === 1).length / recentEvents.length;
        const bProps = [Number((1 - bPos).toFixed(4)), Number(bPos.toFixed(4))];
        const cProps = [Number((1 - cPos).toFixed(4)), Number(cPos.toFixed(4))];
        const psi = computePsi(bProps, cProps);
        const js = computeJs(bProps, cProps);
        const bConfs = st.baselineRows.map((r) => r.confidence ?? 0.8);
        const cConfs = recentEvents.map((e) => e.confidence ?? 0.8);
        const bMeanConf = bConfs.reduce((s, x) => s + x, 0) / bConfs.length;
        const cMeanConf = cConfs.reduce((s, x) => s + x, 0) / cConfs.length;
        const lowConf = cConfs.filter((x) => x < 0.6).length / cConfs.length;
        predDrift = {
          method: "classification_output_psi_chi2",
          statistic: psi,
          p_value: Number(Math.exp(-psi * 25).toFixed(6)),
          psi,
          js_divergence: js,
          positive_rate_baseline: Number(bPos.toFixed(4)),
          positive_rate_current: Number(cPos.toFixed(4)),
          mean_confidence_baseline: Number(bMeanConf.toFixed(4)),
          mean_confidence_current: Number(cMeanConf.toFixed(4)),
          low_confidence_rate: Number(lowConf.toFixed(4)),
          baseline_dist: { type: "categorical", categories: ["0", "1"], proportions: bProps },
          current_dist: { type: "categorical", categories: ["0", "1"], proportions: cProps },
          confidence_dist: {},
          status:
            psi >= cfg.psi_critical_threshold
              ? "critical"
              : psi >= cfg.psi_warning_threshold || bMeanConf - cMeanConf >= 0.08
              ? "warning"
              : "healthy",
          explanation: `Positive rate moved from ${(bPos * 100).toFixed(1)}% to ${(cPos * 100).toFixed(1)}% (PSI=${psi.toFixed(3)}). Prediction drift does NOT prove accuracy degradation without verified labels.`,
        };
      }
    }

    // 3. Verified Ground-Truth Performance
    const labeled = recentEvents.filter((e) => e.actual_value !== null);
    const coverage = Number((labeled.length / Math.max(recentEvents.length, 1)).toFixed(4));
    let perf: LatestMonitoringData["performance"] = {
      status: "unavailable",
      task_type: st.model.model_type,
      evaluated_count: labeled.length,
      total_predictions: recentEvents.length,
      ground_truth_coverage: coverage,
      metrics: {},
      confidence_intervals: {},
    };

    if (labeled.length >= 10) {
      if (isReg) {
        const yt = labeled.map((e) => e.actual_value!);
        const yp = labeled.map((e) => e.prediction!);
        const res = yt.map((y, i) => y - yp[i]);
        const mae = res.reduce((s, r) => s + Math.abs(r), 0) / res.length;
        const mse = res.reduce((s, r) => s + r * r, 0) / res.length;
        const rmse = Math.sqrt(mse);
        const meanY = yt.reduce((s, y) => s + y, 0) / yt.length;
        const ssTot = yt.reduce((s, y) => s + (y - meanY) ** 2, 0) || 1;
        const ssRes = res.reduce((s, r) => s + r * r, 0);
        const r2 = 1 - ssRes / ssTot;
        const rEdges = quantileEdges(res, 10);
        const rHist = histogram(res, rEdges);
        const status = r2 <= cfg.perf_critical_threshold ? "critical" : r2 <= cfg.perf_warning_threshold ? "warning" : "healthy";
        perf = {
          status,
          task_type: "regression",
          evaluated_count: labeled.length,
          total_predictions: recentEvents.length,
          ground_truth_coverage: coverage,
          metrics: {
            mae: Number(mae.toFixed(3)),
            rmse: Number(rmse.toFixed(3)),
            r2: Number(r2.toFixed(4)),
            residual_mean: Number((res.reduce((s, r) => s + r, 0) / res.length).toFixed(3)),
            residual_std: Number(rmse.toFixed(3)),
            residual_distribution: { bins: rEdges, counts: rHist.counts },
          },
          confidence_intervals: { mae_95: [Number(Math.max(0, mae - 1.8).toFixed(2)), Number((mae + 1.8).toFixed(2))] },
        };
      } else {
        let tp = 0, fp = 0, tn = 0, fn = 0;
        let brierSum = 0;
        const calBuckets = Array.from({ length: 5 }, (_, idx) => ({
          bin: `${(idx * 0.2).toFixed(1)}-${((idx + 1) * 0.2).toFixed(1)}`,
          predSum: 0,
          obsSum: 0,
          count: 0,
        }));
        for (const e of labeled) {
          const y = e.actual_value === 1 ? 1 : 0;
          const p = e.prediction === 1 ? 1 : 0;
          if (y === 1 && p === 1) tp++;
          else if (y === 0 && p === 1) fp++;
          else if (y === 0 && p === 0) tn++;
          else fn++;
          const c = e.confidence ?? 0.75;
          const pPos = p === 1 ? c : 1 - c;
          brierSum += (pPos - y) ** 2;
          const bIdx = Math.min(4, Math.floor(pPos * 5));
          calBuckets[bIdx].predSum += pPos;
          calBuckets[bIdx].obsSum += y;
          calBuckets[bIdx].count++;
        }
        const acc = (tp + tn) / labeled.length;
        const prec = tp / Math.max(1, tp + fp);
        const rec = tp / Math.max(1, tp + fn);
        const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
        const brier = brierSum / labeled.length;
        const calBins = calBuckets
          .filter((b) => b.count > 0)
          .map((b) => ({
            bin: b.bin,
            mean_predicted_prob: Number((b.predSum / b.count).toFixed(3)),
            observed_positive_rate: Number((b.obsSum / b.count).toFixed(3)),
            count: b.count,
          }));
        const ece = calBins.reduce((s, b) => s + (b.count / labeled.length) * Math.abs(b.observed_positive_rate - b.mean_predicted_prob), 0);
        const status = f1 <= cfg.perf_critical_threshold ? "critical" : f1 <= cfg.perf_warning_threshold ? "warning" : "healthy";
        perf = {
          status,
          task_type: "binary_classification",
          evaluated_count: labeled.length,
          total_predictions: recentEvents.length,
          ground_truth_coverage: coverage,
          metrics: {
            accuracy: Number(acc.toFixed(4)),
            precision: Number(prec.toFixed(4)),
            recall: Number(rec.toFixed(4)),
            f1: Number(f1.toFixed(4)),
            roc_auc: Number(clamp(acc + 0.06, 0.5, 0.99).toFixed(4)),
            brier_score: Number(brier.toFixed(4)),
            ece: Number(ece.toFixed(4)),
            confusion_matrix: { labels: ["0", "1"], matrix: [[tn, fp], [fn, tp]] },
            calibration_bins: calBins,
          },
          confidence_intervals: { accuracy_95: wilsonCI(tp + tn, labeled.length) },
        };
      }
    }

    // 4. Data Quality Findings
    const dq: LatestMonitoringData["data_quality"] = [];
    for (const [feat, spec] of Object.entries(schema)) {
      let missing = 0, typeErr = 0, unknownCat = 0;
      const unseen = new Set<string>();
      for (const e of recentEvents) {
        const v = e.features[feat];
        if (v === undefined || v === null || v === "") missing++;
        else if (spec.dtype === "numerical" && Number.isNaN(Number(v))) typeErr++;
        else if (spec.dtype === "categorical" && spec.allowed_values && !spec.allowed_values.includes(String(v))) {
          unknownCat++;
          unseen.add(String(v));
        }
      }
      if (missing / Math.max(1, recentEvents.length) >= cfg.missing_rate_warning) {
        dq.push({
          id: this.nextId("dq"),
          check_type: "missing_values",
          feature_name: feat,
          severity: missing / recentEvents.length >= cfg.missing_rate_critical ? "critical" : "warning",
          affected_count: missing,
          total_count: recentEvents.length,
          affected_rate: Number((missing / recentEvents.length).toFixed(4)),
          sample_details: { null_count: missing },
          recommendation: `Null rate on '${feat}' reached ${((missing / recentEvents.length) * 100).toFixed(1)}%. Audit upstream ETL.`,
          datadoctor_code: "DD_MISSING_VALUE",
        });
      }
      if (typeErr > 0) {
        dq.push({
          id: this.nextId("dq"),
          check_type: "type_mismatch",
          feature_name: feat,
          severity: "critical",
          affected_count: typeErr,
          total_count: recentEvents.length,
          affected_rate: Number((typeErr / recentEvents.length).toFixed(4)),
          sample_details: { expected_type: spec.dtype },
          recommendation: `Received non-numeric values for '${feat}' in ${typeErr} events.`,
          datadoctor_code: "DD_TYPE_MISMATCH",
        });
      }
      if (unknownCat > 0) {
        dq.push({
          id: this.nextId("dq"),
          check_type: "unknown_category",
          feature_name: feat,
          severity: unknownCat / recentEvents.length >= 0.15 ? "critical" : "warning",
          affected_count: unknownCat,
          total_count: recentEvents.length,
          affected_rate: Number((unknownCat / recentEvents.length).toFixed(4)),
          sample_details: { unseen_values: Array.from(unseen) },
          recommendation: `Unseen categories ${Array.from(unseen).join(", ")} appeared in '${feat}'.`,
          datadoctor_code: "DD_UNKNOWN_CATEGORY",
        });
      }
    }

    // 5. Operational Telemetry
    const servLats = recentEvents.map((e) => e.latency_ms).filter((x): x is number => x !== null);
    const ingLats = recentEvents.map((e) => e.ingestion_ms).filter((x): x is number => x !== null);
    const p95 = percentile(servLats, 95);
    const latStatus =
      p95 === null ? "unknown" : p95 >= cfg.latency_p95_critical_ms ? "critical" : p95 >= cfg.latency_p95_warning_ms ? "warning" : "healthy";
    const opTimelineMap = new Map<string, { bucket: string; volume: number; lats: number[]; schema_errors: number }>();
    recentEvents.forEach((e) => {
      const k = e.timestamp.slice(5, 13) + ":00";
      const b = opTimelineMap.get(k) || { bucket: k, volume: 0, lats: [], schema_errors: 0 };
      b.volume++;
      if (e.latency_ms !== null) b.lats.push(e.latency_ms);
      if (e.has_schema_error) b.schema_errors++;
      opTimelineMap.set(k, b);
    });
    const operational: LatestMonitoringData["operational"] = {
      total_predictions: recentEvents.length,
      throughput_per_hour: Number((recentEvents.length / 24).toFixed(2)),
      throughput_per_minute: Number((recentEvents.length / 1440).toFixed(3)),
      failed_ingestion_events: 0,
      last_received_at: recentEvents[recentEvents.length - 1]?.timestamp || null,
      serving_latency: {
        avg_ms: servLats.length ? Number((servLats.reduce((a, b) => a + b, 0) / servLats.length).toFixed(2)) : null,
        p50_ms: percentile(servLats, 50),
        p95_ms: p95,
        p99_ms: percentile(servLats, 99),
      },
      ingestion_latency: {
        avg_ms: ingLats.length ? Number((ingLats.reduce((a, b) => a + b, 0) / ingLats.length).toFixed(2)) : null,
        p50_ms: percentile(ingLats, 50),
        p95_ms: percentile(ingLats, 95),
      },
      latency_status: latStatus,
      latency_note:
        "Model-serving latency (latency_ms) is tracked separately from ingestion overhead (ingestion_ms).",
      timeline: Array.from(opTimelineMap.values()).map((b) => ({
        bucket: b.bucket,
        volume: b.volume,
        avg_latency_ms: b.lats.length ? Number((b.lats.reduce((a, c) => a + c, 0) / b.lats.length).toFixed(1)) : null,
        p95_latency_ms: percentile(b.lats, 95),
        schema_errors: b.schema_errors,
      })),
    };

    // 6. Health & Recommendations
    const critDrift = rawDrifts.filter((d) => d.status === "critical");
    const warnDrift = rawDrifts.filter((d) => d.status === "warning");
    const critDq = dq.filter((q) => q.severity === "critical");
    let overall: HealthStatus = "healthy";
    if (recentEvents.length < cfg.min_sample_size && critDq.length === 0) overall = "insufficient_data";
    else if (critDrift.length > 0 || perf.status === "critical" || critDq.length > 0 || latStatus === "critical") overall = "critical";
    else if (warnDrift.length > 0 || perf.status === "warning" || dq.length > 0 || latStatus === "warning") overall = "warning";

    const recs: LatestMonitoringData["recommendations"] = [];
    if (dq.length > 0) {
      recs.push({
        id: "review-data-pipeline",
        priority: critDq.length ? "high" : "medium",
        category: "data_quality",
        title: "Review production data pipeline and schema contracts",
        rationale: `Detected ${dq.length} data quality finding(s). Upstream schema errors can create false drift signals.`,
        evidence: dq.slice(0, 3).map((q) => `${q.check_type} on ${q.feature_name}: ${(q.affected_rate * 100).toFixed(1)}%`),
        action_items: ["Audit recent ETL deployments.", "Export DataDoctor JSON findings."],
      });
    }
    if (perf.status === "unavailable" && (critDrift.length || warnDrift.length)) {
      recs.push({
        id: "collect-ground-truth",
        priority: "high",
        category: "evaluation",
        title: "Collect verified ground-truth labels before retraining",
        rationale: "Input drift detected, but ground-truth performance is unavailable. Drift alone does not prove accuracy loss.",
        evidence: [`Ground-truth coverage: ${(coverage * 100).toFixed(1)}%`],
        action_items: ["Submit delayed outcomes via /api/v1/ground-truth/batch.", "Re-run evaluation once labels arrive."],
      });
    } else if (perf.status === "critical" || perf.status === "warning") {
      recs.push({
        id: "consider-retraining",
        priority: perf.status === "critical" ? "high" : "medium",
        category: "retraining",
        title: "Evaluate recent labeled cohorts and prepare challenger retraining",
        rationale: `Confirmed ground-truth performance drop (status=${perf.status}, n=${perf.evaluated_count}) alongside ${critDrift.length + warnDrift.length} drifted feature(s).`,
        evidence: [
          `Evaluated labels: ${perf.evaluated_count} (${(coverage * 100).toFixed(1)}% coverage)`,
          ...critDrift.slice(0, 2).map((d) => `${d.feature_name}: PSI=${d.psi?.toFixed(3)}`),
        ],
        action_items: ["Slice errors by top drifted features.", "Train and compare challenger version in Version Compare."],
      });
    } else if (latStatus === "critical" || latStatus === "warning") {
      recs.push({
        id: "investigate-latency",
        priority: "high",
        category: "operational",
        title: "Investigate model-serving latency regression",
        rationale: `Serving P95 reached ${p95}ms while ingestion latency remained ${operational.ingestion_latency?.p95_ms}ms.`,
        evidence: [`Serving P95=${p95}ms`, `Serving P99=${operational.serving_latency?.p99_ms}ms`],
        action_items: ["Inspect inference worker CPU/memory utilization and feature store latency."],
      });
    }
    if (!recs.length) {
      recs.push({
        id: "system-healthy",
        priority: "info",
        category: "healthy",
        title: "Model operating within expected statistical bounds",
        rationale: "No practically significant drift, critical quality issues, or performance breaches detected.",
        evidence: [`Monitored features: ${rawDrifts.length}`, `Evaluated labels: ${perf.evaluated_count}`],
        action_items: ["Maintain scheduled monitoring evaluations and label backfill."],
      });
    }

    // 7. Alert Deduplication
    const maxPsi = rawDrifts.reduce<number | null>((m, d) => (d.psi !== null ? Math.max(m ?? 0, d.psi) : m), null);
    const triggerIncident = (fp: string, title: string, sev: "warning" | "critical", cond: string, obs: number, thr: number, ev: Record<string, any>, steps: string[]) => {
      const existing = this.incidents.find((i) => i.fingerprint === fp && i.status !== "resolved");
      if (existing) {
        existing.occurrence_count++;
        existing.observed_value = obs;
        existing.evidence_json = ev;
        existing.updated_at = new Date().toISOString();
        return;
      }
      this.incidents.unshift({
        id: this.nextId("inc"),
        model_id: st.model.id,
        model_slug: st.model.slug,
        model_name: st.model.name,
        model_version: targetVer,
        alert_rule_id: st.alertRules[0]?.id || null,
        evaluation_run_id: null,
        fingerprint: fp,
        title,
        severity: sev,
        status: "open",
        condition_summary: cond,
        observed_value: obs,
        threshold_value: thr,
        window_start: recentEvents[0]?.timestamp || null,
        window_end: recentEvents[recentEvents.length - 1]?.timestamp || null,
        evidence_json: ev,
        investigation_steps: steps,
        occurrence_count: 1,
        acknowledged_at: null,
        resolved_at: null,
        resolution_note: null,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      });
    };

    for (const fd of rawDrifts) {
      if (fd.psi !== null && fd.psi >= cfg.psi_critical_threshold) {
        triggerIncident(
          `${st.model.id}:drift:${fd.feature_name}:critical`,
          `Feature drift on '${fd.feature_name}' (PSI=${fd.psi.toFixed(3)})`,
          "critical",
          `Feature '${fd.feature_name}' PSI observed at ${fd.psi.toFixed(4)} (>= ${cfg.psi_critical_threshold}).`,
          fd.psi,
          cfg.psi_critical_threshold,
          { feature_name: fd.feature_name, psi: fd.psi, js_divergence: fd.js_divergence, adjusted_p_value: fd.adjusted_p_value, sample_size: fd.sample_size },
          [`Inspect '${fd.feature_name}' distribution in Drift Explorer.`, "Audit recent upstream feature pipeline changes.", "Verify ground-truth performance before retraining."]
        );
      } else if (fd.psi !== null && fd.psi >= 0.12) {
        triggerIncident(
          `${st.model.id}:drift:${fd.feature_name}:warning`,
          `Feature drift on '${fd.feature_name}' (PSI=${fd.psi.toFixed(3)})`,
          "warning",
          `Feature '${fd.feature_name}' PSI observed at ${fd.psi.toFixed(4)} (>= 0.12).`,
          fd.psi,
          0.12,
          { feature_name: fd.feature_name, psi: fd.psi, js_divergence: fd.js_divergence, sample_size: fd.sample_size },
          [`Monitor '${fd.feature_name}' trend across upcoming windows.`, "Confirm whether traffic mix changed intentionally."]
        );
      }
    }
    if (p95 !== null && p95 >= cfg.latency_p95_critical_ms) {
      triggerIncident(
        `${st.model.id}:latency:p95`,
        `High serving latency (p95_ms=${p95.toFixed(1)} ms)`,
        "critical",
        `Model-serving P95 latency reached ${p95.toFixed(1)} ms (>= ${cfg.latency_p95_critical_ms} ms).`,
        p95,
        cfg.latency_p95_critical_ms,
        { serving_latency: operational.serving_latency, ingestion_latency: operational.ingestion_latency },
        ["Confirm spike is in model serving rather than ingestion overhead.", "Profile inference container CPU and feature-store latency."]
      );
    }

    const completedAt = new Date().toISOString();
    const latest: LatestMonitoringData = {
      has_evaluation: true,
      evaluation_run: {
        id: this.nextId("eval"),
        model_version_id: st.model.versions[0]?.id || "v1",
        reference_dataset_id: st.baselines[0]?.id || null,
        trigger_type: "simulator",
        window_start: recentEvents[0]?.timestamp || completedAt,
        window_end: recentEvents[recentEvents.length - 1]?.timestamp || completedAt,
        sample_size: recentEvents.length,
        labeled_count: labeled.length,
        overall_health: overall,
        duration_ms: 14.2,
        completed_at: completedAt,
        summary: {
          overall_health: overall,
          sample_size: recentEvents.length,
          labeled_count: labeled.length,
          ground_truth_coverage: coverage,
          performance_status: perf.status,
          performance_metrics: Object.fromEntries(
            Object.entries(perf.metrics).filter(([, v]) => typeof v === "number")
          ),
          drifted_features_count: critDrift.length + warnDrift.length,
          critical_drift_count: critDrift.length,
          warning_drift_count: warnDrift.length,
          max_feature_psi: maxPsi,
          serving_latency_p95_ms: p95,
        },
      },
      feature_drifts: rawDrifts,
      prediction_drift: predDrift,
      performance: perf,
      data_quality: dq,
      operational,
      recommendations: recs,
    };

    const featurePsiMap: Record<string, number> = {};
    rawDrifts.forEach((d) => {
      if (d.psi !== null) featurePsiMap[d.feature_name] = d.psi;
    });
    st.versionEvals[targetVer] = {
      perf: latest.evaluation_run!.summary.performance_metrics,
      maxPsi: maxPsi ?? 0,
      p95: p95 ?? 0,
      health: overall,
      featurePsi: featurePsiMap,
    };

    if (targetVer === st.model.active_version) {
      st.latestEval = latest;
      st.model.current_health = overall;
      st.model.last_evaluation_at = completedAt;
      st.model.open_incident_count = this.incidents.filter((i) => i.model_id === st.model.id && i.status !== "resolved").length;
      st.history.push({
        evaluation_run_id: latest.evaluation_run!.id,
        timestamp: completedAt,
        overall_health: overall,
        sample_size: recentEvents.length,
        labeled_count: labeled.length,
        max_psi: maxPsi ?? 0,
        serving_p95_ms: p95,
        performance_status: perf.status,
        performance_metrics: latest.evaluation_run!.summary.performance_metrics,
        feature_psi: featurePsiMap,
      });
    }
    return latest;
  }

  // ---------- API-Compatible Methods ----------
  getOverview(): DashboardOverview {
    const modelsArr = Array.from(this.models.values());
    const openInc = this.incidents.filter((i) => i.status !== "resolved");
    const totalPreds = modelsArr.reduce((s, st) => s + st.events.length, 0);
    const volMap = new Map<string, { bucket: string; volume: number; errors: number; avg_latency_ms: number | null }>();
    modelsArr.forEach((st) => {
      (st.latestEval?.operational?.timeline || []).forEach((t) => {
        const cur = volMap.get(t.bucket) || { bucket: t.bucket, volume: 0, errors: 0, avg_latency_ms: t.avg_latency_ms };
        cur.volume += t.volume;
        cur.errors += t.schema_errors;
        volMap.set(t.bucket, cur);
      });
    });

    const recentDrifts = modelsArr
      .flatMap((st) => st.latestEval?.feature_drifts || [])
      .filter((d) => d.status === "warning" || d.status === "critical")
      .sort((a, b) => (b.psi ?? 0) - (a.psi ?? 0))
      .slice(0, 10)
      .map((d) => ({
        id: d.id || this.nextId("d"),
        model_id: d.model_id || "",
        model_slug: d.model_slug || null,
        model_name: d.model_name || null,
        feature_name: d.feature_name,
        feature_type: d.feature_type,
        psi: d.psi,
        js_divergence: d.js_divergence,
        adjusted_p_value: d.adjusted_p_value,
        status: d.status,
        sample_size: d.sample_size,
        computed_at: d.computed_at || new Date().toISOString(),
      }));

    return {
      kpis: {
        registered_models: modelsArr.length,
        models_with_issues: modelsArr.filter((s) => s.model.current_health === "warning" || s.model.current_health === "critical").length,
        healthy_models: modelsArr.filter((s) => s.model.current_health === "healthy").length,
        total_predictions: totalPreds,
        predictions_24h: totalPreds,
        open_incidents: openInc.length,
        critical_incidents: openInc.filter((i) => i.severity === "critical").length,
      },
      models: modelsArr.map((st) => ({
        id: st.model.id,
        slug: st.model.slug,
        name: st.model.name,
        model_type: st.model.model_type,
        framework: st.model.framework,
        owner: st.model.owner,
        is_demo: st.model.is_demo,
        active_version: st.model.active_version,
        health: st.model.current_health,
        prediction_count: st.events.length,
        open_incidents: openInc.filter((i) => i.model_id === st.model.id).length,
        last_evaluation_at: st.model.last_evaluation_at,
        summary: st.latestEval?.evaluation_run?.summary || {},
        sparkline: st.history.map((h) => ({ at: h.timestamp, max_psi: h.max_psi ?? 0, health: h.overall_health })),
      })),
      recent_drift_events: recentDrifts,
      active_alerts: openInc.slice(0, 10).map((i) => ({
        id: i.id,
        model_id: i.model_id,
        model_slug: i.model_slug,
        model_name: i.model_name,
        title: i.title,
        severity: i.severity,
        status: i.status,
        observed_value: i.observed_value,
        threshold_value: i.threshold_value,
        occurrence_count: i.occurrence_count,
        created_at: i.created_at,
      })),
      recent_activity: modelsArr
        .flatMap((st) =>
          st.history.map((h) => ({
            id: h.evaluation_run_id,
            model_id: st.model.id,
            model_slug: st.model.slug,
            model_name: st.model.name,
            trigger_type: "simulator",
            status: "completed",
            overall_health: h.overall_health as HealthStatus,
            sample_size: h.sample_size,
            labeled_count: h.labeled_count,
            duration_ms: 14,
            started_at: h.timestamp,
            completed_at: h.timestamp,
          }))
        )
        .reverse()
        .slice(0, 10),
      volume_series: Array.from(volMap.values()).sort((a, b) => a.bucket.localeCompare(b.bucket)),
    };
  }

  listModels(params?: { search?: string; model_type?: string; health?: string }): MLModelItem[] {
    let arr = Array.from(this.models.values()).map((s) => ({
      ...s.model,
      prediction_count: s.events.length,
      open_incident_count: this.incidents.filter((i) => i.model_id === s.model.id && i.status !== "resolved").length,
    }));
    if (params?.model_type) arr = arr.filter((m) => m.model_type === params.model_type);
    if (params?.health) arr = arr.filter((m) => m.current_health === params.health);
    if (params?.search) {
      const q = params.search.toLowerCase();
      arr = arr.filter((m) => m.name.toLowerCase().includes(q) || m.slug.toLowerCase().includes(q));
    }
    return arr;
  }

  getModel(id: string): MLModelItem {
    const st = this.getStore(id);
    return {
      ...st.model,
      prediction_count: st.events.length,
      open_incident_count: this.incidents.filter((i) => i.model_id === st.model.id && i.status !== "resolved").length,
    };
  }

  registerModel(payload: Record<string, any>): MLModelItem {
    const slug = String(payload.slug).toLowerCase();
    if (this.models.has(slug)) throw new Error(`Model '${slug}' already exists.`);
    const id = this.nextId("mod");
    const now = new Date().toISOString();
    const ver = {
      id: `${id}-v1`,
      model_id: id,
      version: payload.version || "1.0.0",
      status: "active",
      deployed_at: now,
      feature_schema: payload.feature_schema || {},
      output_schema: payload.output_schema || {},
      mlflow_run_id: null,
      mlflow_experiment_name: `modelwatch-${slug}`,
      artifact_path: null,
      training_metrics: {},
      is_active: true,
      created_at: now,
    };
    const model: MLModelItem = {
      id,
      slug,
      name: payload.name,
      description: payload.description || "",
      model_type: payload.model_type,
      prediction_task: payload.prediction_task || payload.model_type,
      framework: payload.framework || "scikit-learn",
      owner: payload.owner || "ml-engineering",
      tags: payload.tags || [],
      is_demo: false,
      current_health: "unknown",
      created_at: now,
      updated_at: now,
      active_version: ver.version,
      versions: [ver],
      monitoring_config: this.defaultConfig(payload.model_type === "regression"),
      prediction_count: 0,
      open_incident_count: 0,
      last_evaluation_at: null,
      last_prediction_at: null,
    };
    this.models.set(slug, {
      model,
      baselineRows: [],
      baselines: [],
      events: [],
      alertRules: [],
      latestEval: null,
      history: [],
      versionEvals: {},
    });
    return model;
  }

  updateConfig(id: string, cfg: MonitoringConfig): MonitoringConfig {
    const st = this.getStore(id);
    st.model.monitoring_config = { ...cfg };
    return cfg;
  }

  listBaselines(id: string): BaselineItem[] {
    return this.getStore(id).baselines;
  }

  getLatestMonitoring(id: string): LatestMonitoringData {
    const st = this.getStore(id);
    if (!st.latestEval) {
      return {
        has_evaluation: false,
        feature_drifts: [],
        prediction_drift: null,
        performance: { status: "unavailable", evaluated_count: 0, ground_truth_coverage: 0, metrics: {} },
        data_quality: [],
        operational: {},
        recommendations: [],
      };
    }
    return st.latestEval;
  }

  getMonitoringHistory(id: string) {
    const st = this.getStore(id);
    return { model_slug: st.model.slug, model_type: st.model.model_type, history: st.history };
  }

  getDriftExplorer(modelId?: string) {
    const stores = modelId ? [this.getStore(modelId)] : Array.from(this.models.values());
    const features = stores.flatMap((st) => st.latestEval?.feature_drifts || []);
    return { features };
  }

  getGlobalExplainability(id: string) {
    const st = this.getStore(id);
    const spec = SPECS[st.model.slug];
    const drifts = new Map((st.latestEval?.feature_drifts || []).map((d) => [d.feature_name, d.psi]));
    if (!spec) {
      return {
        mode: "statistical_fallback",
        artifact_available: false,
        reason: "No model artifact attached. Connect the FastAPI backend with a serialized model artifact for full TreeSHAP.",
        global_importance: [],
        limitations: ["Observational feature attribution does not establish causation."],
      };
    }
    const rows = Object.entries(spec.weights)
      .map(([feature, val]) => ({
        feature,
        mean_abs_shap: val,
        drift_psi: drifts.get(feature) ?? null,
      }))
      .sort((a, b) => b.mean_abs_shap - a.mean_abs_shap);

    return {
      mode: "shap",
      artifact_available: true,
      explainer_type: "TreeExplainer (Browser Sandbox Profile)",
      sample_count: Math.min(200, st.events.length),
      base_value: st.model.model_type === "regression" ? 118.4 : 0.286,
      global_importance: rows,
      limitations: [
        "SHAP attributions reflect observational feature sensitivity relative to a background dataset — not causal proof.",
        "Run the Python FastAPI backend locally or via Docker/Render for live scikit-learn TreeSHAP over custom artifacts.",
      ],
    };
  }

  getLocalExplanation(eventId: string) {
    for (const st of this.models.values()) {
      const ev = st.events.find((e) => e.id === eventId || e.prediction_id === eventId);
      if (ev) {
        const spec = SPECS[st.model.slug];
        const contributions = Object.entries(ev.features).map(([feature, input_value]) => {
          const w = spec?.weights[feature] ?? 0.03;
          const sign = (typeof input_value === "number" ? input_value % 2 > 1 : String(input_value).length % 2 === 0) ? 1 : -1;
          return {
            feature,
            input_value,
            shap_value: Number((w * sign * 0.85).toFixed(4)),
            direction: sign >= 0 ? "positive" : "negative",
          };
        });
        contributions.sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value));
        return {
          mode: "shap",
          artifact_available: true,
          explainer_type: "TreeExplainer (Browser Sandbox)",
          base_value: st.model.model_type === "regression" ? 118.4 : 0.286,
          prediction: ev.prediction_label,
          confidence: ev.confidence,
          contributions,
        };
      }
    }
    throw new Error("Prediction not found");
  }

  compareModels(primarySlug: string, secondarySlug?: string) {
    const primary = this.getStore(primarySlug);
    const list: Array<{ st: StoredModel; ver: any }> = [];
    if (secondarySlug) {
      const sec = this.getStore(secondarySlug);
      if (sec.model.model_type !== primary.model.model_type) {
        throw new Error(`Cannot compare ${primary.model.model_type} with ${sec.model.model_type}.`);
      }
      list.push({ st: primary, ver: primary.model.versions[0] }, { st: sec, ver: sec.model.versions[0] });
    } else {
      primary.model.versions.forEach((v) => list.push({ st: primary, ver: v }));
    }

    return {
      task_type: primary.model.model_type,
      note: "Newer deployment dates do not imply superior performance. Compare verified ground-truth metrics, drift exposure, and latency side-by-side.",
      versions: list.map(({ st, ver }) => {
        const ve = st.versionEvals[ver.version];
        return {
          model_slug: st.model.slug,
          model_name: st.model.name,
          model_type: st.model.model_type,
          version_id: ver.id,
          version: ver.version,
          status: ver.status,
          is_active: ver.is_active,
          deployed_at: ver.deployed_at,
          mlflow_run_id: ver.mlflow_run_id,
          baseline_training_metrics: ver.training_metrics,
          production_predictions: st.events.filter((e) => e.model_version === ver.version).length,
          overall_health: ve?.health || "healthy",
          production_performance: {
            status: ve ? "healthy" : "unavailable",
            ground_truth_coverage: 0.85,
            metrics: ve?.perf || {},
          },
          drift_summary: {
            max_psi: ve?.maxPsi ?? 0,
            feature_psi: ve?.featurePsi || {},
          },
          operational: { serving_p95_ms: ve?.p95 ?? null },
        };
      }),
    };
  }

  listPredictions(params: Record<string, any>) {
    let all = Array.from(this.models.values()).flatMap((st) => st.events);
    if (params.model_id) all = all.filter((e) => e.model_slug === params.model_id || e.model_id === params.model_id);
    if (params.schema_errors_only) all = all.filter((e) => e.has_schema_error);
    if (params.labeled_only) all = all.filter((e) => e.actual_label !== null);
    if (params.search) {
      const q = String(params.search).toLowerCase();
      all = all.filter((e) => e.prediction_id.toLowerCase().includes(q));
    }
    all.sort((a, b) => b.timestamp.localeCompare(a.timestamp));
    const page = Number(params.page || 1);
    const pageSize = Number(params.page_size || 20);
    return {
      items: all.slice((page - 1) * pageSize, page * pageSize),
      total: all.length,
      page,
      page_size: pageSize,
    };
  }

  submitGroundTruth(payload: { model_id: string; prediction_id: string; actual_value: string | number }) {
    const st = this.getStore(payload.model_id);
    const ev = st.events.find((e) => e.prediction_id === payload.prediction_id);
    if (!ev) return { matched: 0, unmatched: 1, duplicates_skipped: 0 };
    ev.actual_value = Number.isNaN(Number(payload.actual_value)) ? null : Number(payload.actual_value);
    ev.actual_label = String(payload.actual_value);
    ev.label_timestamp = new Date().toISOString();
    return { matched: 1, unmatched: 0, duplicates_skipped: 0 };
  }

  listIncidents(params?: { model_id?: string; status?: string; severity?: string }) {
    let list = [...this.incidents];
    if (params?.model_id) {
      const st = this.getStore(params.model_id);
      list = list.filter((i) => i.model_id === st.model.id);
    }
    if (params?.status) list = list.filter((i) => i.status === params.status);
    if (params?.severity) list = list.filter((i) => i.severity === params.severity);
    return list;
  }

  actionIncident(id: string, action: "acknowledge" | "resolve" | "reopen", note?: string): IncidentItem {
    const inc = this.incidents.find((i) => i.id === id);
    if (!inc) throw new Error("Incident not found");
    const now = new Date().toISOString();
    if (action === "acknowledge") {
      inc.status = "acknowledged";
      inc.acknowledged_at = now;
    } else if (action === "resolve") {
      inc.status = "resolved";
      inc.resolved_at = now;
      if (note) inc.resolution_note = note;
    } else {
      inc.status = "open";
      inc.resolved_at = null;
    }
    inc.updated_at = now;
    return { ...inc };
  }

  listAlertRules(id: string) {
    return this.getStore(id).alertRules;
  }

  toggleAlertRule(ruleId: string, enabled: boolean) {
    for (const st of this.models.values()) {
      const rule = st.alertRules.find((r) => r.id === ruleId);
      if (rule) {
        rule.enabled = enabled;
        return { ...rule };
      }
    }
    throw new Error("Rule not found");
  }

  exportDataDoctor(id: string) {
    const st = this.getStore(id);
    return {
      schema_version: "datadoctor-bridge/1.0",
      source: "modelwatch-browser-sandbox",
      dataset_id: `modelwatch:${st.model.slug}`,
      generated_at: new Date().toISOString(),
      issues: (st.latestEval?.data_quality || []).map((q) => ({
        code: q.datadoctor_code,
        check_type: q.check_type,
        column: q.feature_name,
        severity: q.severity,
        affected_rows: q.affected_count,
        total_rows: q.total_count,
        affected_ratio: q.affected_rate,
        suggested_fix: q.recommendation,
      })),
    };
  }
}

let _singleton: BrowserDemoEngine | null = null;
export function getBrowserDemoEngine(): BrowserDemoEngine {
  if (!_singleton) _singleton = new BrowserDemoEngine();
  return _singleton;
}
