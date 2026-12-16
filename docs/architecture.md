# Architecture — Drift-Aware ML API

```mermaid
flowchart LR
    Client --> API[FastAPI ml-api/app.py]
    API --> Iris[Iris model]
    API --> Registry[Churn registry versions]
    API --> Log[prediction log JSONL]
    Train[train.py / train_churn.py] --> Reference[reference data]
    Log --> Drift[drift_monitor.py PSI]
    Reference --> Drift
    Drift --> Report[GET /drift-report]
    Drift -. offline .-> Evidently[Evidently HTML report]
    Report --> Proposal[retrain recommended]
    Proposal --> Workflow[GitHub Actions retrain.yml]
    Workflow --> Gate[retrain.py accuracy gate]
    Gate --> PR[pull request]
    PR --> Review[human review + merge]
    Review --> Iris
    Review --> Registry
```

## Components

- `ml-api/app.py` — FastAPI service: `/health`, `/predict`,
  `/predict/churn`, `/models`, `/prediction-log/summary`,
  `/drift-report`. Honest 501s before training, 409 before enough
  logged rows for a drift score.
- `ml-api/train.py` — Iris logistic-regression pipeline,
  deterministic stratified 105/45 split, model + metadata +
  training-split reference data.
- `ml-api/train_churn.py` + `ml-api/registry.py` — synthetic churn
  model registered as versioned `models/churn/v<N>/` folders;
  registering never overwrites a version.
- `ml-api/prediction_log.py` — append-only JSONL prediction log and
  reference-data save/load (features, label, probability, model
  version; no personal data). JSONL, not parquet, so the log adds
  no dependency; Evidently reads the rows directly.
- `ml-api/drift_monitor.py` — stdlib per-feature PSI scoring for
  the API and CLI (exit 0 no drift / 3 drift / 2 not enough data),
  plus lazy Evidently `DataDriftPreset` HTML for humans.
- `ml-api/retrain.py` + `.github/workflows/retrain.yml` — reviewed
  retraining: human dispatch, held-out accuracy gate, PR only on
  approval, human merge. No auto-merge, no auto-deploy.
- `Dockerfile` — runtime-only image (Evidently/pandas excluded),
  trains both models at build, non-root, `$PORT`, `/health`
  healthcheck. CI builds it and smoke-tests the live container.

## Decisions

- **FastAPI, not Flask**, for this service: async + automatic
  request validation fit a prediction API better.
- **Drift triggers a proposal, not a swap.** A retrained model is
  reviewed before it replaces the old one — a silent swap would
  hide a bad retrain.
- **Stdlib scoring, heavy reporting offline.** The request path
  never imports pandas; Evidently is the human reporting layer.
- **Synthetic churn, labelled everywhere.** Zero budget and no real
  churn dataset; the label travels with every artefact.
- **Free tier only.** Local + Docker first; no paid hosting, and no
  live-demo URL is claimed until a deploy actually answers.
