"""Retrain gate: decide whether a candidate model may go to review (Day 6).

Day 5's drift report only *recommends* a retrain. This module is the
other half of that promise: a retrained candidate is compared with the
incumbent it would replace, and it may only proceed to a pull request
for human review when

* its held-out accuracy does not drop below the incumbent's
  (``--tolerance`` defaults to 0.0, i.e. no drop at all), and
* when ``--require-drift`` is set, a Day 5 drift report for the same
  model actually says ``retrain_recommended: true``.

Nothing here merges, deploys, or swaps a model. The best outcome is
``approved_for_pr: true`` — a human still reviews and merges the PR
the workflow opens. Stdlib-only, so the gate runs anywhere the
metadata JSON can be read.

Exit codes for the workflow to branch on: 0 approved for PR,
4 rejected by the gate (accuracy drop / drift not recommended),
2 missing or invalid input.
"""

import argparse
import json
import math
import sys
from pathlib import Path

EXIT_APPROVED = 0
EXIT_INVALID = 2
EXIT_REJECTED = 4


def _check_metadata(metadata: dict, role: str) -> dict:
    """Validate the fields the gate relies on; return them cleaned."""
    if not isinstance(metadata, dict):
        raise ValueError(f"{role} metadata must be a JSON object")
    accuracy = metadata.get("held_out_accuracy")
    if (
        not isinstance(accuracy, (int, float))
        or isinstance(accuracy, bool)
        or not math.isfinite(accuracy)
        or not 0.0 <= accuracy <= 1.0
    ):
        raise ValueError(f"{role} held_out_accuracy must be a number in [0, 1]")
    held_out_rows = metadata.get("held_out_rows")
    if not isinstance(held_out_rows, int) or isinstance(held_out_rows, bool):
        raise ValueError(f"{role} held_out_rows must be an integer")
    if held_out_rows <= 0:
        raise ValueError(f"{role} held_out_rows must be positive")
    feature_names = metadata.get("feature_names")
    if (
        not isinstance(feature_names, list)
        or not feature_names
        or not all(isinstance(name, str) and name for name in feature_names)
    ):
        raise ValueError(f"{role} feature_names must be a non-empty list of names")
    return {
        "held_out_accuracy": float(accuracy),
        "held_out_rows": held_out_rows,
        "feature_names": list(feature_names),
        "dataset": metadata.get("dataset"),
        "synthetic": bool(metadata.get("synthetic", False)),
    }


def evaluate_candidate(
    model_name: str,
    candidate: dict,
    incumbent: dict | None = None,
    drift_report: dict | None = None,
    require_drift: bool = False,
    tolerance: float = 0.0,
) -> dict:
    """Gate decision for one candidate; raises ValueError on bad input.

    A rejection is a normal outcome, not an error: it comes back as
    ``approved_for_pr: false`` with the reasons listed, so the
    workflow can show *why* no PR was opened.
    """
    if not model_name or not isinstance(model_name, str):
        raise ValueError("model_name must be a non-empty string")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite number >= 0")
    cand = _check_metadata(candidate, "candidate")
    reasons: list[str] = []
    incumbent_summary = None
    accuracy_delta = None

    if incumbent is None:
        reasons.append("no incumbent model metadata; first model goes to review")
    else:
        inc = _check_metadata(incumbent, "incumbent")
        incumbent_summary = inc
        if inc["feature_names"] != cand["feature_names"]:
            raise ValueError(
                "candidate feature_names do not match the incumbent; "
                "refusing to compare models with different inputs"
            )
        if inc["dataset"] is not None and cand["dataset"] != inc["dataset"]:
            raise ValueError(
                "candidate dataset does not match the incumbent dataset; "
                "refusing to compare accuracies across datasets"
            )
        accuracy_delta = round(cand["held_out_accuracy"] - inc["held_out_accuracy"], 6)
        if accuracy_delta < -tolerance:
            reasons.append(
                "held-out accuracy dropped "
                f"{inc['held_out_accuracy']:.6f} -> "
                f"{cand['held_out_accuracy']:.6f} "
                f"(delta {accuracy_delta:+.6f}, tolerance {tolerance})"
            )
        else:
            reasons.append(
                "held-out accuracy did not drop beyond tolerance "
                f"(delta {accuracy_delta:+.6f}, tolerance {tolerance})"
            )

    drift_recommended = None
    if drift_report is not None:
        if not isinstance(drift_report, dict):
            raise ValueError("drift report must be a JSON object")
        report_model = drift_report.get("model_name")
        if report_model is not None and report_model != model_name:
            raise ValueError(
                f"drift report is for {report_model!r}, not {model_name!r}"
            )
        drift_recommended = drift_report.get("retrain_recommended")
        if not isinstance(drift_recommended, bool):
            raise ValueError("drift report retrain_recommended must be true/false")
    if require_drift:
        if drift_recommended is None:
            reasons.append("drift required but no drift report supplied")
        elif not drift_recommended:
            reasons.append("drift report does not recommend a retrain")
        else:
            reasons.append("drift report recommends a retrain")

    rejected = any(
        marker in reason
        for reason in reasons
        for marker in (
            "accuracy dropped",
            "no drift report supplied",
            "does not recommend",
        )
    )
    return {
        "model_name": model_name,
        "approved_for_pr": not rejected,
        "reasons": reasons,
        "tolerance": tolerance,
        "require_drift": require_drift,
        "drift_recommended": drift_recommended,
        "candidate": cand,
        "incumbent": incumbent_summary,
        "accuracy_delta": accuracy_delta,
        # Provenance travels with the decision: a synthetic churn
        # candidate stays labelled synthetic in the PR body.
        "synthetic": cand["synthetic"],
        "next_step": (
            "open a pull request for human review; do not merge automatically"
            if not rejected
            else "no pull request; keep the incumbent model"
        ),
    }


def _load_json(path: Path, role: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{role} file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{role} file is not valid JSON: {path}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    """CLI: print the gate decision JSON; exit 0 / 4 / 2 (see module)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["iris", "churn"])
    parser.add_argument("--candidate-metadata", required=True, type=Path)
    parser.add_argument("--incumbent-metadata", type=Path, default=None)
    parser.add_argument("--drift-report", type=Path, default=None)
    parser.add_argument("--require-drift", action="store_true")
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        decision = evaluate_candidate(
            args.model,
            _load_json(args.candidate_metadata, "candidate metadata"),
            incumbent=(
                _load_json(args.incumbent_metadata, "incumbent metadata")
                if args.incumbent_metadata
                else None
            ),
            drift_report=(
                _load_json(args.drift_report, "drift report")
                if args.drift_report
                else None
            ),
            require_drift=args.require_drift,
            tolerance=args.tolerance,
        )
    except ValueError as exc:
        print(json.dumps({"error": "invalid_input", "message": str(exc)}))
        return EXIT_INVALID

    text = json.dumps(decision, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return EXIT_APPROVED if decision["approved_for_pr"] else EXIT_REJECTED


if __name__ == "__main__":
    sys.exit(main())
