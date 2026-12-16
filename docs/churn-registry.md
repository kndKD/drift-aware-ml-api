# Churn model + model registry — Day 3

```bash
pip install -r ml-api/requirements.txt
python ml-api/train_churn.py        # registers models/churn/v1, then v2, ...
uvicorn app:app --app-dir ml-api
curl -X POST localhost:8000/predict/churn \
  -H 'content-type: application/json' \
  -d '{"tenure_months": 2, "monthly_charges": 120,
       "support_tickets_90d": 6, "late_payments_12m": 5,
       "usage_gb_month": 10}'
curl localhost:8000/models
```

## Synthetic data, labelled as such

There is no real churn dataset in this repo, so `train_churn.py`
generates 1,200 synthetic rows from a documented rule (churn
probability rises with charges, support tickets and late payments;
falls with tenure and usage) with a fixed seed. The metadata in
every registered version carries `"synthetic": true`, and the
held-out metrics describe that synthetic distribution only — never
quote them as real-customer performance. Replacing the generator
with a real export later changes one function; the split, metrics
and registry stay the same.

## Registry layout

```text
ml-api/models/
  churn/
    v1/model.pkl  v1/metadata.json
    v2/model.pkl  v2/metadata.json
```

- Registering always creates the next version and never overwrites
  an existing one, so a Day 6 retrain proposal can sit beside the
  serving model until a human promotes it.
- The directory tree is the source of truth; there is no index file
  to drift out of sync. Incomplete version folders (missing model
  or metadata) are ignored, not served.
- `POST /predict/churn` serves the latest complete churn version
  and reports it as `model_version`. `MODELS_DIR` overrides the
  registry root; `CHURN_MODEL_PATH` points at one model file
  directly (then `model_version` is null). Before any training it
  answers 501 `model_not_trained`, same as the Iris endpoint.
- `GET /models` lists each registered model with its versions and
  latest version. The Day 2 Iris model still lives at
  `models/iris_model.pkl` and is not in the registry yet.
- Only load registry files this project produced: `model.pkl` is a
  pickle, and unpickling untrusted files is unsafe.

Prediction logging and reference data are Day 4; nothing here logs
requests yet, and `/drift-report` still answers 501.
