"""Day 6 tests: retrain gate decisions and the workflow's promises."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml-api"))

from retrain import evaluate_candidate, main  # noqa: E402

IRIS_FEATURES = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
]


def metadata(accuracy, dataset="iris", features=None, synthetic=False):
    return {
        "dataset": dataset,
        "synthetic": synthetic,
        "feature_names": features or IRIS_FEATURES,
        "held_out_rows": 45,
        "held_out_accuracy": accuracy,
    }


def test_equal_accuracy_is_approved_for_pr():
    decision = evaluate_candidate("iris", metadata(0.91), metadata(0.91))
    assert decision["approved_for_pr"] is True
    assert decision["accuracy_delta"] == 0.0
    assert "do not merge automatically" in decision["next_step"]


def test_accuracy_drop_is_rejected():
    decision = evaluate_candidate("iris", metadata(0.85), metadata(0.91))
    assert decision["approved_for_pr"] is False
    assert decision["accuracy_delta"] == pytest.approx(-0.06)
    assert any("accuracy dropped" in r for r in decision["reasons"])


def test_small_drop_within_tolerance_is_approved():
    decision = evaluate_candidate(
        "iris", metadata(0.905), metadata(0.91), tolerance=0.01
    )
    assert decision["approved_for_pr"] is True


def test_first_model_without_incumbent_goes_to_review():
    decision = evaluate_candidate("iris", metadata(0.91))
    assert decision["approved_for_pr"] is True
    assert decision["incumbent"] is None
    assert decision["accuracy_delta"] is None


def test_require_drift_blocks_without_recommendation():
    report = {"model_name": "iris", "retrain_recommended": False}
    decision = evaluate_candidate(
        "iris",
        metadata(0.95),
        metadata(0.91),
        drift_report=report,
        require_drift=True,
    )
    assert decision["approved_for_pr"] is False

    missing = evaluate_candidate(
        "iris", metadata(0.95), metadata(0.91), require_drift=True
    )
    assert missing["approved_for_pr"] is False


def test_require_drift_passes_with_recommendation():
    report = {"model_name": "iris", "retrain_recommended": True}
    decision = evaluate_candidate(
        "iris",
        metadata(0.95),
        metadata(0.91),
        drift_report=report,
        require_drift=True,
    )
    assert decision["approved_for_pr"] is True
    assert decision["drift_recommended"] is True


def test_mismatched_features_or_dataset_refuse_comparison():
    with pytest.raises(ValueError, match="feature_names"):
        evaluate_candidate("iris", metadata(0.95, features=["a"]), metadata(0.91))
    with pytest.raises(ValueError, match="dataset"):
        evaluate_candidate("iris", metadata(0.95, dataset="other"), metadata(0.91))
    with pytest.raises(ValueError, match="drift report is for"):
        evaluate_candidate(
            "iris",
            metadata(0.95),
            metadata(0.91),
            drift_report={"model_name": "churn", "retrain_recommended": True},
            require_drift=True,
        )


def test_invalid_metadata_is_rejected_as_input():
    for bad in (metadata(1.5), metadata(-0.1), metadata("high")):
        with pytest.raises(ValueError, match="held_out_accuracy"):
            evaluate_candidate("iris", bad, metadata(0.91))
    bad_rows = metadata(0.91)
    bad_rows["held_out_rows"] = 0
    with pytest.raises(ValueError, match="held_out_rows"):
        evaluate_candidate("iris", bad_rows, metadata(0.91))


def test_synthetic_label_travels_with_decision():
    decision = evaluate_candidate(
        "churn",
        metadata(0.74, dataset="synthetic_churn", synthetic=True),
        metadata(0.73, dataset="synthetic_churn", synthetic=True),
    )
    assert decision["approved_for_pr"] is True
    assert decision["synthetic"] is True


def test_cli_exit_codes(tmp_path, capsys):
    candidate = tmp_path / "candidate.json"
    incumbent = tmp_path / "incumbent.json"
    candidate.write_text(json.dumps(metadata(0.85)), encoding="utf-8")
    incumbent.write_text(json.dumps(metadata(0.91)), encoding="utf-8")
    code = main(
        [
            "--model",
            "iris",
            "--candidate-metadata",
            str(candidate),
            "--incumbent-metadata",
            str(incumbent),
        ]
    )
    assert code == 4  # gate rejected: no PR
    assert json.loads(capsys.readouterr().out)["approved_for_pr"] is False

    candidate.write_text(json.dumps(metadata(0.92)), encoding="utf-8")
    code = main(
        [
            "--model",
            "iris",
            "--candidate-metadata",
            str(candidate),
            "--incumbent-metadata",
            str(incumbent),
            "--output",
            str(tmp_path / "decision.json"),
        ]
    )
    assert code == 0
    saved = json.loads((tmp_path / "decision.json").read_text(encoding="utf-8"))
    assert saved["approved_for_pr"] is True
    capsys.readouterr()  # drain the approved decision before the next call

    code = main(
        [
            "--model",
            "iris",
            "--candidate-metadata",
            str(tmp_path / "missing.json"),
        ]
    )
    assert code == 2
    assert json.loads(capsys.readouterr().out)["error"] == "invalid_input"


def test_workflow_dispatches_gates_and_never_auto_merges():
    workflow = (ROOT / ".github" / "workflows" / "retrain.yml").read_text(
        encoding="utf-8"
    )
    assert "workflow_dispatch:" in workflow
    assert "ml-api/retrain.py" in workflow
    assert "gh pr create" in workflow
    # The reviewed-retrain promise: a PR for a human, never a merge.
    assert "gh pr merge" not in workflow
    assert "--auto" not in workflow
    # PR step only runs when the gate approved (exit 0).
    assert "steps.gate.outputs.exit_code == '0'" in workflow
    assert "steps.gate.outputs.exit_code == '4'" in workflow
    # Incumbent metadata is preserved before retraining overwrites it.
    assert workflow.index("Preserve incumbent") < workflow.index("Retrain candidate")
