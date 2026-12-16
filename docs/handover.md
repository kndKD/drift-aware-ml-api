# Handover — Project 6 → Project 7 (adversarial-guardrail-api)

Project 6 (drift-aware-ml-api, 16–23 Dec) hands Project 7 a serving
pattern, not just code:

## What Project 7 inherits

- **FastAPI serving shape**: validated request models, honest 501
  before a model exists, `/health`, versioned registry, and a
  prediction log with no personal data. Project 7 puts this API on
  Kubernetes with a guardrail middleware in front of it.
- **The honesty rules**: synthetic data labelled in every artefact,
  measured-impact slots left pending until a real run fills them,
  `scripts/check_docs.py` blocking unmeasured claims.
- **Reviewed automation**: drift → proposal → gate → PR → human
  merge. Project 7's guardrail should follow the same rule —
  block or flag adversarial input visibly, never silently rewrite
  a prediction.
- **Docker discipline**: runtime-only requirements, models trained
  at build, non-root, `$PORT`, healthcheck, CI smoke test against
  the live container.

## Open items Project 7 should not inherit as done

- No measured drift detection lead time yet (needs a timed drift
  injection against the running service; see `results/README.md`).
- No retrain time-saved number yet (needs a timed manual retrain).
- Churn is synthetic; a real dataset swap changes metrics, not the
  pipeline.
- The prediction log has no rotation and lives on local/container
  disk; Project 7 on Kubernetes needs a deliberate answer for log
  persistence before claiming drift works there.
- No live demo URL exists yet; Docker + CI smoke is the verified
  surface.

## Suggested first step for Project 7

Serve this same API shape behind the guardrail middleware locally
first (outlier / prompt-injection / rate-limit checks as separate,
tested units), then containerise and deploy to Minikube/kind —
keeping the Day 5 drift endpoint reachable so guardrail and drift
signals can be compared on the same traffic.
