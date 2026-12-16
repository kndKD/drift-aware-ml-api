# Prediction logging and reference data (Day 4)

Day 5's Evidently drift report compares two distributions. Day 4
creates both, stdlib-only — no new dependency until Evidently itself
lands.

## Reference data: what the model trained on

`train.py` and `train_churn.py` now save their **training split**
beside the model:

- `ml-api/models/reference/iris_reference.jsonl` — 105 rows
- `ml-api/models/reference/churn_reference.jsonl` — 840 rows
- a matching `.json` file per model with provenance and per-feature
  mean/min/max

Held-out rows are deliberately excluded: the model never learned
from them, so they do not describe its training distribution. The
churn reference keeps its `"synthetic": true` label — drift against
it measures movement away from the synthetic distribution, not away
from real customers.

## Prediction log: what the model has served

Every successful `POST /predict` and `POST /predict/churn` appends
one JSON line to `ml-api/models/logs/predictions.jsonl` (override
with `PREDICTION_LOG_PATH`):

```json
{"timestamp": "...", "model_name": "churn", "model_version": 1,
 "features": {"tenure_months": 2.0, "...": 0.0},
 "label": "churn", "probability": 0.83}
```

- Append-only: rows are never edited or deleted by the API, so a
  drift report can be reproduced from the file as it stood.
- Features, label, probability and model version only — no caller
  identity, headers or other personal data.
- Failed predictions (501 before training, 422 on bad input) are not
  logged; the log holds served inputs, nothing else.
- If the log write fails, the prediction still succeeds but the
  response carries `"logged": false` — a short log is visible, never
  silent, because a silently shortened log would understate drift.
- A corrupt log line raises on read rather than being skipped, for
  the same reason.

`GET /prediction-log/summary` returns per-model counts and
first/last timestamps without exposing the logged rows.

## What Day 5 still owes

`GET /drift-report` stays an honest 501
(`drift_report_not_built_yet`). Day 5 adds Evidently, compares the
log against the reference per feature, and reports drift — measured
on a deliberately shifted test set, per the project plan. No drift
score, detection lead time or retrain claim exists until then.
