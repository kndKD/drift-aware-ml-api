# Drift-Aware ML API

**Innovation: Drift Detection + Auto-Retraining (reviewed, never silent)**

Serve trained ML models (Iris, then Churn) as a FastAPI service,
log every prediction, watch the served inputs for drift against the
training distribution, and propose a retrain when drift passes a
threshold. The retrained model arrives as a pull request a human
reviews — nothing swaps a model silently.

## What it does

| Endpoint | Behaviour |
|---|---|
| `GET /health` | Liveness: `{"status": "healthy", ...}` |
| `POST /predict` | Iris label + probabilities; honest 501 until trained |
| `POST /predict/churn` | Churn label + probability + registry `model_version` |
| `GET /models` | Versioned model registry listing |
| `GET /prediction-log/summary` | Per-model logged-prediction counts |
| `GET /drift-report?model=iris\|churn` | Per-feature PSI drift vs training reference; 501 before training, 409 below 20 logged rows |

Drift scoring is stdlib Population Stability Index (PSI ≥ 0.2 =
drifted feature; dataset drifted when at least half the features
are, Evidently's default share). Evidently AI generates the human
HTML report offline (`ml-api/drift_monitor.py --evidently-html`).
When drift recommends a retrain, a human dispatches the
**Retrain (reviewed)** GitHub Actions workflow; a gate approves the
candidate for a pull request only if held-out accuracy does not
drop, and a human merges. See
[docs/retraining.md](docs/retraining.md).

## Run it

Docker (trains both models at build, non-root, `$PORT` honoured):

```bash
docker build -t drift-aware-ml-api .
docker run --rm -p 8000:8000 drift-aware-ml-api
python scripts/demo_requests.py --seed 20
```

Or locally:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r ml-api/requirements.txt -r requirements-dev.txt
python ml-api/train.py && python ml-api/train_churn.py
uvicorn app:app --reload --app-dir ml-api
python -m pytest -q
```

## Honest data notes

- **Iris** is the real, classic toy dataset. Held-out accuracy is
  recorded in the model metadata with its split (105 train / 45
  held-out); it is a pipeline proof, not a production claim.
- **Churn** data is **synthetic**: 1,200 deterministic rows from a
  documented rule in `ml-api/train_churn.py`, labelled
  `"synthetic": true` in every registry version, reference file,
  gate decision, and retrain PR. Its metrics describe the synthetic
  distribution only — never real customers.
- Prediction logging stores features, label, probability, and model
  version only. No personal data.

## Status (Days 1–8)

Day 1 skeleton · Day 2 Iris training + `/predict` · Day 3 synthetic
churn + versioned registry · Day 4 prediction logging + reference
data · Day 5 drift report · Day 6 reviewed retrain workflow ·
Day 7 Docker + CI smoke + demo requests · Day 8 this wrap-up,
architecture, changelog, and handover to Project 7.

## Measurable impact — pending, not claimed

- Drift detection lead time: to be measured with a timed, deliberate
  drift injection against the running service; the evidence file is
  defined in [results/README.md](results/README.md) and does not
  exist yet.
- Retrain time saved: to be measured against a timed manual
  retrain; not claimed in advance.

`scripts/check_docs.py` blocks lead-time / time-saved / unscoped
accuracy claims in these docs until the measured evidence exists.

## What I learned

- A drift score on a handful of rows is noise: the 20-row minimum
  and the honest 409 matter more than the score itself.
- Keeping the request path stdlib-only (PSI) and the heavy
  reporting stack (Evidently/pandas, ~1 GB) offline keeps the
  serving image small and the endpoint fast.
- Synthetic data is fine for proving a pipeline, as long as the
  label travels with every artefact it touches — metadata,
  reference data, gate decisions, PR bodies.
- "Auto-retraining" worth trusting is a proposal with a gate and a
  human merge, not a silent swap.

## Challenges

- Evidently 0.7.23 breaks on pandas 3.x (a removed helper import);
  the pins in `ml-api/requirements.txt` are the verified pair.
- CI cannot compute drift itself: the prediction log lives with the
  running service, not in git, so the retrain workflow takes a
  committed drift-report JSON or the human dispatch as judgement.
- Retraining on the same data and seed produces the same model;
  the workflow correctly finds no diff and opens no PR. A real
  retrain needs new data — which is what drift is signalling.
- The prediction log grows without rotation; fine at portfolio
  scale, noted rather than solved early.
