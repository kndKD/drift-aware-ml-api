# Results — measured evidence only

This folder holds measured evidence when it exists. Until then it
holds definitions, and the README's impact slots stay pending.

## `drift-lead-time.json` (does not exist yet)

Created by a timed drift-injection run against the running
service: inject shifted inputs at a recorded time, poll
`/drift-report`, record when `retrain_recommended` first turns
true. Expected shape:

```json
{
  "injected_at": "<ISO 8601>",
  "detected_at": "<ISO 8601>",
  "lead_time_seconds": 0,
  "model": "iris",
  "shift": "<what was shifted, by how much>",
  "rows_logged": 0
}
```

A labelled fixture proving the detector fires is pipeline proof,
not a lead time.

## `retrain-timing.json` (does not exist yet)

Created by timing one manual retrain (train, evaluate, compare,
open PR by hand) against one workflow dispatch doing the same.
Expected shape:

```json
{
  "manual_seconds": 0,
  "workflow_seconds": 0,
  "model": "iris",
  "notes": "<machine, date, what was included>"
}
```

`scripts/check_docs.py` fails the docs if a lead-time, time-saved,
or unscoped accuracy claim appears before these files exist.
