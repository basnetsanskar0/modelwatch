import { useState } from "react";
import { Check, Code2, Copy, KeyRound, ShieldAlert, Terminal } from "lucide-react";
import { API_BASE_URL } from "@/services/api";
import { Panel, PanelHeader } from "@/components/ui/primitives";

function CodeBlock({ code, id }: { code: string; id: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="relative">
      <button
        onClick={() => {
          navigator.clipboard?.writeText(code);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        }}
        className="absolute right-2.5 top-2.5 inline-flex items-center gap-1 rounded border border-border-strong bg-elevated px-2 py-1 text-[10px] text-muted hover:text-foreground"
        aria-label={`Copy ${id}`}
      >
        {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
        {copied ? "Copied" : "Copy"}
      </button>
      <pre className="overflow-x-auto rounded-md border border-border bg-[#0D1017] p-3.5 font-mono text-[11px] leading-relaxed text-slate-200">
        {code}
      </pre>
    </div>
  );
}

export function IntegrationPage() {
  const curlPrediction = `curl -X POST "${API_BASE_URL}/predictions" \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: mw-dev-key-local" \\
  -d '{
    "model_id": "customer-churn",
    "model_version": "1.1.0",
    "prediction_id": "pred-2026-0001",
    "timestamp": "2026-12-23T12:00:00Z",
    "features": {
      "monthly_charges": 85.5,
      "tenure_months": 14,
      "support_tickets_30d": 2,
      "usage_hours_week": 16.4,
      "contract_type": "monthly",
      "payment_method": "credit_card"
    },
    "prediction": 1,
    "confidence": 0.87,
    "latency_ms": 42.1
  }'`;

  const curlGroundTruth = `curl -X POST "${API_BASE_URL}/ground-truth/batch" \\
  -H "Content-Type: application/json" \\
  -H "X-API-Key: mw-dev-key-local" \\
  -d '{
    "outcomes": [
      {
        "model_id": "customer-churn",
        "prediction_id": "pred-2026-0001",
        "actual_value": 1,
        "label_timestamp": "2026-12-24T09:00:00Z"
      }
    ]
  }'`;

  const pythonSdkSnippet = `from modelwatch import ModelWatchClient

with ModelWatchClient(base_url="${API_BASE_URL}", api_key="mw-dev-key-local") as mw:
    # Measure model serving latency independently from ingestion time
    with mw.track_inference() as timer:
        pred = int(model.predict([feature_row])[0])
        conf = float(model.predict_proba([feature_row]).max())

    mw.log_prediction(
        model_id="customer-churn",
        model_version="1.1.0",
        prediction_id="pred-2026-0001",
        features={
            "monthly_charges": 85.5,
            "tenure_months": 14,
            "support_tickets_30d": 2,
            "usage_hours_week": 16.4,
            "contract_type": "monthly",
            "payment_method": "credit_card",
        },
        prediction=pred,
        confidence=conf,
        latency_ms=timer["latency_ms"],
    )

    # Later, when delayed ground-truth outcomes arrive:
    mw.log_ground_truth(
        model_id="customer-churn",
        prediction_id="pred-2026-0001",
        actual_value=1,
    )`;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold tracking-tight flex items-center gap-2">
          <Code2 className="h-5 w-5 text-accent" />
          Integration, SDK & Security
        </h1>
        <p className="text-xs text-muted mt-0.5">
          Documented ingestion contracts, Python SDK quickstart, and operational deployment boundaries.
        </p>
      </div>

      {/* API Endpoint Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Panel>
          <PanelHeader
            title="REST API Endpoints"
            subtitle={`Base URL: ${API_BASE_URL}`}
            action={<Terminal className="h-4 w-4 text-muted" />}
          />
          <div className="divide-y divide-border font-mono text-xs">
            {[
              ["POST", "/models", "Register model & schema (no artifact needed)"],
              ["POST", "/models/{id}/baselines", "Upload CSV/Parquet/JSON reference baseline"],
              ["POST", "/predictions", "Ingest single prediction event (idempotent)"],
              ["POST", "/predictions/batch", "Batch ingest up to 5,000 events"],
              ["POST", "/ground-truth/batch", "Match delayed actual outcomes by prediction_id"],
              ["POST", "/models/{id}/evaluate", "Trigger sync or async Celery evaluation"],
              ["GET", "/models/{id}/quality/datadoctor-export", "Export DataDoctor bridge JSON"],
            ].map(([method, path, desc]) => (
              <div key={path} className="px-4 py-2.5 flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                      method === "POST"
                        ? "bg-indigo-500/15 text-indigo-400"
                        : "bg-emerald-500/15 text-emerald-400"
                    }`}
                  >
                    {method}
                  </span>
                  <span className="text-foreground truncate">{path}</span>
                </div>
                <span className="font-sans text-[11px] text-muted text-right hidden sm:block">
                  {desc}
                </span>
              </div>
            ))}
          </div>
        </Panel>

        <Panel>
          <PanelHeader
            title="Authentication & Deployment Notice"
            subtitle="Foundational API security configuration"
            action={<KeyRound className="h-4 w-4 text-muted" />}
          />
          <div className="p-4 space-y-3 text-xs text-muted leading-relaxed">
            <div className="rounded-md border border-border bg-elevated/60 p-3 font-mono text-[11px] text-foreground">
              Header: <span className="text-accent">X-API-Key: &lt;your-api-key&gt;</span>
              <br />
              Local dev default: <span className="text-emerald-400">mw-dev-key-local</span>
            </div>
            <p>
              API keys are validated with constant-time comparison and configured exclusively via environment variables (<code className="font-mono text-foreground">API_KEYS</code>). All requests are validated by Pydantic v2 schemas, rate-limited per client, and logged with automatic secret redaction.
            </p>
            <div className="rounded-md border border-amber-500/30 bg-amber-500/10 p-3 text-amber-300 flex gap-2">
              <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5" />
              <span>
                <strong>Local vs. Production Scope:</strong> A local demonstration deployment is not equivalent to a fully hardened, multi-tenant production service. For production rollout, terminate TLS behind a reverse proxy, rotate keys via a secret manager, enable PostgreSQL row-level isolation, and avoid logging PII features.
              </span>
            </div>
          </div>
        </Panel>
      </div>

      {/* Python SDK */}
      <Panel>
        <PanelHeader
          title="Python SDK Quickstart (sdk/python)"
          subtitle="Install locally via: pip install -e ./sdk/python"
        />
        <div className="p-4">
          <CodeBlock code={pythonSdkSnippet} id="python-sdk" />
        </div>
      </Panel>

      {/* cURL Examples */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Panel>
          <PanelHeader title="Ingest Prediction Event (cURL)" subtitle="Deduplicated by (model_id, prediction_id)" />
          <div className="p-4">
            <CodeBlock code={curlPrediction} id="curl-pred" />
          </div>
        </Panel>
        <Panel>
          <PanelHeader title="Submit Delayed Ground Truth (cURL)" subtitle="Links verified labels to historical predictions" />
          <div className="p-4">
            <CodeBlock code={curlGroundTruth} id="curl-gt" />
          </div>
        </Panel>
      </div>
    </div>
  );
}
