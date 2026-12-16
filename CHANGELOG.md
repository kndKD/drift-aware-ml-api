# Changelog — Drift-Aware ML API

## Day 8 — wrap-up (23 Dec 2026)

- Full-week README (Days 1–8, What I learned, Challenges),
  architecture refresh, Project 7 handover, results evidence
  definitions, and `scripts/check_docs.py` blocking unmeasured
  lead-time / time-saved / accuracy claims.

## Day 7 — Docker + CI + demo (22 Dec 2026)

- Runtime-only Docker image (Evidently/pandas excluded), both
  models trained at build, non-root, `$PORT`, `/health`
  healthcheck; CI docker job builds and smoke-tests the live
  container; `scripts/demo_requests.py` demo checks.

## Day 6 — reviewed retrain workflow (21 Dec 2026)

- `ml-api/retrain.py` accuracy gate (exit 0 approved / 4 rejected /
  2 invalid) and `workflow_dispatch` retrain workflow that opens a
  PR only on gate approval. No auto-merge, no auto-deploy.

## Day 5 — drift report (20 Dec 2026)

- `ml-api/drift_monitor.py` stdlib PSI scoring + lazy Evidently
  HTML; real `GET /drift-report` (501 before training, 409 below
  20 logged rows); Evidently/pandas pins verified as a pair.

## Day 4 — prediction logging + reference data (19 Dec 2026)

- Append-only JSONL prediction log (no personal data),
  `/prediction-log/summary`, training-split reference data saved by
  both trainers (churn reference labelled synthetic).

## Day 3 — churn model + registry (18 Dec 2026)

- Synthetic churn model (labelled synthetic everywhere) and a
  versioned model registry that never overwrites a version;
  `POST /predict/churn`, `GET /models`.

## Day 2 — Iris training + predict (17 Dec 2026)

- Deterministic stratified Iris training with held-out accuracy in
  metadata; real `POST /predict` with honest 501 before training.

## Day 1 — skeleton (14 Nov 2026)

- FastAPI skeleton (`/health` live, `/predict` and `/drift-report`
  honestly 501), CI, architecture, README.
