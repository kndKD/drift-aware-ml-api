"""Demo requests against a running drift-aware-ml-api (Day 7).

Stdlib only. Checks /health, one Iris prediction, one churn
prediction (synthetic model — the label describes that distribution
only), the model registry listing, the prediction-log summary, and
the drift report. /drift-report honestly answers 409 until at least
20 predictions are logged; pass --seed 20 to send that many Iris
predictions first so the report can score.

Usage:
    python scripts/demo_requests.py [--base-url http://localhost:8000]
                                    [--seed 20]

Exit codes: 0 = every check answered as expected, 1 = a check
failed or the service is unreachable, 2 = bad arguments.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

IRIS_SAMPLE = {"features": [5.1, 3.5, 1.4, 0.2]}  # a setosa row
CHURN_SAMPLE = {
    "tenure_months": 24,
    "monthly_charges": 65.0,
    "support_tickets_90d": 1,
    "late_payments_12m": 0,
    "usage_gb_month": 180.0,
}


def call(base_url: str, method: str, path: str, payload=None):
    """Return (status, parsed_json); HTTP errors are answers too."""
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def run(base_url: str, seed: int) -> int:
    checks = []

    status, body = call(base_url, "GET", "/health")
    checks.append(("GET /health", status == 200, body))

    status, body = call(base_url, "POST", "/predict", IRIS_SAMPLE)
    checks.append(("POST /predict (iris)", status == 200, body))

    status, body = call(base_url, "POST", "/predict/churn", CHURN_SAMPLE)
    checks.append(("POST /predict/churn (synthetic)", status == 200, body))

    for _ in range(seed):
        call(base_url, "POST", "/predict", IRIS_SAMPLE)
    if seed:
        print(f"seeded {seed} iris predictions for the drift report")

    status, body = call(base_url, "GET", "/models")
    checks.append(("GET /models", status == 200, body))

    status, body = call(base_url, "GET", "/prediction-log/summary")
    checks.append(("GET /prediction-log/summary", status == 200, body))

    status, body = call(base_url, "GET", "/drift-report?model=iris")
    # 200 = scored; 409 = honestly not enough logged rows yet.
    checks.append(("GET /drift-report?model=iris", status in (200, 409), body))

    failed = 0
    for name, ok, body in checks:
        print(f"{'OK  ' if ok else 'FAIL'} {name}: {json.dumps(body)[:200]}")
        failed += 0 if ok else 1
    return 1 if failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="extra iris predictions to send before /drift-report",
    )
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be >= 0")
    try:
        return run(args.base_url, args.seed)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"FAIL service unreachable at {args.base_url}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
