"""Standalone CLI entrypoint to drive demo simulation scenarios against a running ModelWatch API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="ModelWatch Scenario Simulator CLI")
    parser.add_argument("--api-url", default="http://localhost:8000/api/v1")
    parser.add_argument("--api-key", default="mw-dev-key-local")
    parser.add_argument(
        "--model",
        default="customer-churn",
        choices=["customer-churn", "loan-default-risk", "energy-consumption"],
    )
    parser.add_argument(
        "--scenario",
        default="gradual_drift",
        choices=[
            "healthy",
            "gradual_drift",
            "sudden_drift",
            "prediction_drift",
            "performance_degradation",
            "schema_errors",
            "latency_spike",
        ],
    )
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--no-ground-truth", action="store_true")
    parser.add_argument("--reset", action="store_true", help="Reset demo environment before running")
    args = parser.parse_args()

    headers = {"X-API-Key": args.api_key}
    with httpx.Client(base_url=args.api_url, headers=headers, timeout=60.0) as client:
        if args.reset:
            r = client.post("/simulator/reset")
            r.raise_for_status()
            print("Reset demo environment:", json.dumps(r.json(), indent=2))

        r = client.post(
            "/simulator/run",
            json={
                "model_slug": args.model,
                "scenario": args.scenario,
                "count": args.count,
                "include_ground_truth": not args.no_ground_truth,
                "run_evaluation": True,
            },
        )
        r.raise_for_status()
        print(json.dumps(r.json(), indent=2))


if __name__ == "__main__":
    main()
