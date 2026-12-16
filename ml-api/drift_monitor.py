"""Drift report: recent logged inputs vs training reference (Day 5).

Two layers, deliberately:

* The score the API serves is computed here with the standard library
  only — Population Stability Index (PSI) per feature, using quantile
  bins taken from the reference distribution. PSI < 0.1 is the usual
  "no significant shift" band, 0.1-0.2 moderate, >= 0.2 significant;
  a feature counts as drifted at PSI >= 0.2 and the dataset counts as
  drifted when at least half its features are (the same 0.5 drift
  share Evidently's DataDriftPreset uses by default). This keeps
  ``GET /drift-report`` fast and dependency-light: no pandas import on
  the request path.
* Evidently AI (pinned in requirements.txt) is the reporting layer:
  ``evidently_html_report`` runs its DataDriftPreset over the same
  reference/current rows and writes the full HTML report for a human
  to inspect. It is imported lazily, only when that report is asked
  for, so a missing/broken Evidently install never takes the API down.

Drift here only ever *recommends* a retrain proposal
(``retrain_recommended``). Nothing swaps a model automatically; Day 6
builds the reviewed retrain workflow that acts on this signal.

A report needs a minimum current sample: below ``MIN_CURRENT_ROWS``
logged predictions the PSI bins are noise, so callers get an honest
"insufficient data" answer instead of a score.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from prediction_log import load_reference, read_predictions

MIN_CURRENT_ROWS = 20
PSI_DRIFT_THRESHOLD = 0.2
DRIFT_SHARE_THRESHOLD = 0.5
_EPSILON = 1e-4


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("quantile of empty values")
    pos = q * (len(sorted_values) - 1)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return sorted_values[int(pos)]
    return sorted_values[low] * (high - pos) + sorted_values[high] * (pos - low)


def _bin_shares(values: list[float], edges: list[float]) -> list[float]:
    counts = [0] * (len(edges) + 1)
    for value in values:
        index = 0
        while index < len(edges) and value > edges[index]:
            index += 1
        counts[index] += 1
    total = len(values)
    return [max(count / total, _EPSILON) for count in counts]


def population_stability_index(
    reference: list[float], current: list[float], bins: int = 10
) -> float:
    """PSI of ``current`` against ``reference`` quantile bins.

    Identical distributions score ~0. A constant reference feature has
    no usable bins: it scores 0.0 while current stays at that constant
    and a large value once current moves off it, rather than dividing
    by a zero-width bin.
    """
    if not reference or not current:
        raise ValueError("PSI needs non-empty reference and current values")
    ordered = sorted(reference)
    edges = sorted(
        {_quantile(ordered, i / bins) for i in range(1, bins)} - {ordered[-1]}
    )
    if not edges:
        return 0.0 if all(v == ordered[0] for v in current) else 1.0
    expected = _bin_shares(reference, edges)
    actual = _bin_shares(current, edges)
    return round(
        sum((a - e) * math.log(a / e) for a, e in zip(actual, expected, strict=True)),
        6,
    )


def build_drift_report(
    model_name: str,
    feature_names: list[str],
    reference_rows: list[dict],
    current_rows: list[dict],
    reference_metadata: dict | None = None,
) -> dict:
    """Per-feature PSI + dataset verdict for one model.

    ``current_rows`` are prediction-log rows (features under a
    ``features`` key); ``reference_rows`` are flat feature dicts as
    saved by Day 4. Raises ValueError when either side is too small
    or a feature is missing, so callers cannot serve a hollow score.
    """
    if len(reference_rows) < MIN_CURRENT_ROWS:
        raise ValueError(
            f"reference has {len(reference_rows)} rows; "
            f"need at least {MIN_CURRENT_ROWS}"
        )
    if len(current_rows) < MIN_CURRENT_ROWS:
        raise ValueError(
            f"only {len(current_rows)} logged predictions for {model_name}; "
            f"need at least {MIN_CURRENT_ROWS} before drift is meaningful"
        )
    features = {}
    for name in feature_names:
        try:
            reference = [float(row[name]) for row in reference_rows]
            current = [float(row["features"][name]) for row in current_rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"feature {name!r} missing or non-numeric") from exc
        psi = population_stability_index(reference, current)
        reference_mean = sum(reference) / len(reference)
        current_mean = sum(current) / len(current)
        features[name] = {
            "psi": psi,
            "drifted": psi >= PSI_DRIFT_THRESHOLD,
            "reference_mean": round(reference_mean, 6),
            "current_mean": round(current_mean, 6),
            "mean_shift_pct": (
                round((current_mean - reference_mean) / reference_mean * 100, 3)
                if reference_mean
                else None
            ),
        }
    drifted = [name for name, stats in features.items() if stats["drifted"]]
    share = round(len(drifted) / len(feature_names), 6) if feature_names else 0.0
    dataset_drift = share >= DRIFT_SHARE_THRESHOLD
    report = {
        "model_name": model_name,
        "reference_rows": len(reference_rows),
        "current_rows": len(current_rows),
        "method": "population_stability_index",
        "psi_drift_threshold": PSI_DRIFT_THRESHOLD,
        "drift_share_threshold": DRIFT_SHARE_THRESHOLD,
        "features": features,
        "drifted_features": drifted,
        "drift_share": share,
        "dataset_drift": dataset_drift,
        # A proposal for Day 6's reviewed retrain workflow, never an
        # automatic model swap.
        "retrain_recommended": dataset_drift,
    }
    if reference_metadata:
        # Provenance travels with the score: synthetic churn reference
        # data must stay labelled synthetic in every report.
        report["reference"] = {
            key: reference_metadata[key]
            for key in ("dataset", "split", "synthetic", "saved_at")
            if key in reference_metadata
        }
    return report


def evidently_html_report(
    feature_names: list[str],
    reference_rows: list[dict],
    current_rows: list[dict],
    output_path: Path,
) -> Path:
    """Write Evidently's DataDriftPreset HTML report for the same rows.

    Imported lazily: Evidently pulls in pandas and friends, which the
    API request path should not pay for. Raises RuntimeError with the
    install hint when Evidently is not available.
    """
    try:
        import pandas as pd
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError as exc:
        raise RuntimeError(
            "Evidently is not installed; run "
            "pip install -r ml-api/requirements.txt to generate the "
            "HTML drift report (the JSON /drift-report score does not "
            "need it)"
        ) from exc
    reference = pd.DataFrame(
        [{name: row[name] for name in feature_names} for row in reference_rows]
    )
    current = pd.DataFrame(
        [
            {name: row["features"][name] for name in feature_names}
            for row in current_rows
        ]
    )
    snapshot = Report([DataDriftPreset()]).run(current, reference)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_path))
    return output_path


def main(argv: list[str] | None = None) -> int:
    """CLI: print the JSON report; exit 3 when drift is detected.

    Exit codes: 0 no dataset drift, 3 dataset drift (retrain
    recommended), 2 missing reference / insufficient logged data —
    so Day 6's workflow can branch on the code alone.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="iris", choices=["iris", "churn"])
    parser.add_argument(
        "--models-dir", default=str(Path(__file__).resolve().parent / "models")
    )
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--evidently-html", default=None)
    args = parser.parse_args(argv)

    models_dir = Path(args.models_dir)
    loaded = load_reference(models_dir, args.model)
    if loaded is None:
        print(
            json.dumps(
                {
                    "error": "no_reference_data",
                    "message": f"No reference data for {args.model}; train first.",
                }
            )
        )
        return 2
    reference_rows, metadata = loaded
    log_path = (
        Path(args.log_path)
        if args.log_path
        else models_dir / "logs" / "predictions.jsonl"
    )
    current_rows = read_predictions(log_path, args.model)
    try:
        report = build_drift_report(
            args.model,
            metadata["feature_names"],
            reference_rows,
            current_rows,
            reference_metadata=metadata,
        )
    except ValueError as exc:
        print(json.dumps({"error": "insufficient_data", "message": str(exc)}))
        return 2
    if args.evidently_html:
        evidently_html_report(
            metadata["feature_names"],
            reference_rows,
            current_rows,
            Path(args.evidently_html),
        )
        report["evidently_html"] = args.evidently_html
    print(json.dumps(report, indent=2))
    return 3 if report["dataset_drift"] else 0


if __name__ == "__main__":
    sys.exit(main())
