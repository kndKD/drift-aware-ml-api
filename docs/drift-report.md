# Drift report (Project 6, Day 5)

`GET /drift-report?model=iris` (or `model=churn`) compares the inputs
the API has actually served — Day 4's append-only prediction log —
against the training distribution saved as reference data.

## How the score works

- Per feature, Population Stability Index (PSI) over quantile bins
  taken from the reference rows. PSI ≥ 0.2 counts a feature as
  drifted (the conventional "significant shift" band).
- The dataset counts as drifted when at least half the features are
  drifted — the same 0.5 drift share Evidently's `DataDriftPreset`
  uses by default.
- The JSON score is computed with the standard library only
  (`ml-api/drift_monitor.py`), so the request path never imports
  pandas. Evidently AI (pinned in `ml-api/requirements.txt`) is the
  reporting layer for humans: generate its full HTML report with

  ```bash
  pip install -r ml-api/requirements.txt
  python ml-api/drift_monitor.py --model iris \
      --evidently-html reports/iris-drift.html
  ```

- The CLI prints the same JSON as the endpoint and exits `0` (no
  drift), `3` (dataset drift — retrain recommended), or `2` (no
  reference / not enough logged data), so Day 6's retrain workflow
  can branch on the exit code.

## Honest states, not hollow scores

- No reference data yet (model never trained): `501 no_reference_data`.
- Fewer than 20 logged predictions for the model:
  `409 insufficient_current_data` with the counts. PSI on a handful
  of rows is noise, so no score is served.
- Reference provenance travels with the report; the churn reference
  is synthetic and stays labelled `synthetic: true`.

## What drift does and does not do

`retrain_recommended: true` is a proposal for Day 6's reviewed
retrain workflow. Nothing retrains or swaps a model automatically.

No detection lead time is claimed yet: that needs a timed drift
injection against the landed service (shift the inputs, measure how
long until `/drift-report` fires), recorded with the run that
produced it.
