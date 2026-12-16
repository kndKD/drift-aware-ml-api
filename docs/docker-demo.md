# Docker + demo (Project 6, Day 7)

## Run it

```bash
docker build -t drift-aware-ml-api .
docker run --rm -p 8000:8000 drift-aware-ml-api
```

The image trains both models at build time (Iris from the real toy
dataset; churn from the labelled synthetic generator), so
`/predict`, `/predict/churn`, `/models` and the drift reference data
work from first boot. It runs as a non-root user, honours `$PORT`
(free-tier hosts inject one), and carries a `/health` healthcheck.

## Why Evidently is not in the image

`ml-api/requirements.txt` pins Evidently + pandas (~1 GB installed)
for the offline HTML drift report. The API itself scores drift with
stdlib PSI in `drift_monitor.py` and never imports them, so the
image installs `ml-api/requirements-runtime.txt` only (FastAPI,
uvicorn, scikit-learn). Generate the Evidently HTML outside the
container:

```bash
pip install -r ml-api/requirements.txt
python ml-api/drift_monitor.py --help
```

## Demo requests

With the container (or a local uvicorn) running:

```bash
python scripts/demo_requests.py            # health/predict/models/summary/drift
python scripts/demo_requests.py --seed 20  # + enough rows for /drift-report
```

`/drift-report` answers 409 until at least 20 predictions are
logged — a drift score on a handful of rows is noise. The demo
prints that answer honestly instead of hiding it.

## CI

The `docker` job in `.github/workflows/ci.yml` builds the image,
starts it, waits for `/health`, and runs the demo script with
`--seed 20` against the live container. That is the first place the
image build is exercised if Docker is unavailable locally.

## Honest limits

- Models baked into the image are build artefacts from the Iris toy
  dataset and the synthetic churn generator. Churn predictions
  describe the synthetic distribution only.
- The prediction log lives in the container filesystem
  (`ml-api/models/logs/`); it does not survive a container restart
  unless a volume is mounted there.
- No live demo URL is claimed until a free-tier deploy actually
  exists and answers.
