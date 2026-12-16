# Reviewed retraining (Project 6, Day 6)

Drift recommends, a human dispatches, the gate decides, a human
merges. Nothing in this project retrains, merges, or deploys a model
automatically.

## The flow

1. **Signal (Day 5).** `GET /drift-report` sets
   `retrain_recommended: true` when at least half the features have
   drifted (PSI ≥ 0.2). That is a proposal, not a trigger.
2. **Dispatch (human).** Run the **Retrain (reviewed)** workflow
   (`.github/workflows/retrain.yml`) from the Actions tab, choosing
   `iris` or `churn`. Optionally require a drift report: tick
   `require_drift` and point `drift_report_path` at a Day 5 report
   JSON committed to the repo. (The prediction log lives with the
   running service, not in git, so CI cannot compute drift itself —
   the report travels as a file, or the dispatch itself is the human
   judgement.)
3. **Gate (`ml-api/retrain.py`).** The workflow preserves the
   incumbent model's metadata, retrains the candidate, then compares
   held-out accuracy. The candidate may proceed only if accuracy does
   not drop (tolerance defaults to 0) and, when required, the drift
   report recommends a retrain. Mismatched feature lists or datasets
   refuse the comparison outright — accuracies across different inputs
   are not comparable.
4. **Review (human).** If the gate approves, the workflow opens a
   pull request carrying the candidate model files and the full gate
   decision JSON. Merging that PR is the promotion step. If the gate
   rejects, no PR is opened, the incumbent stays, and the decision
   (with reasons) is in the run's step summary.

## Exit codes

`retrain.py` exits `0` (approved for PR), `4` (gate rejected — a
normal outcome, reported as a warning), or `2` (missing/invalid
input — a real failure). The workflow branches on these alone.

## Honest limits

- Retraining on the same Iris / synthetic churn data with the same
  seed produces the same model; the workflow then finds no diff and
  opens no PR. That is correct behaviour, not a failure — a real
  retrain needs new data, which is exactly what drift is signalling.
- Churn metrics describe the synthetic distribution only. The
  `synthetic: true` label travels into the gate decision and the PR
  body so a reviewer cannot mistake them for real-customer numbers.
- No retrain time saved is claimed yet. That number needs a timed
  manual retrain to compare against, recorded with the run.
- The workflow installs only scikit-learn (pinned to match
  `ml-api/requirements.txt`); Evidently/pandas are reporting tools
  and stay out of the retrain path.
