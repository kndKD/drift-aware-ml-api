"""Day 5 tests: PSI drift scoring, the /drift-report endpoint's honest
501/409 states, and a deliberately shifted input set being detected.

The shifted rows here are a labelled test fixture proving the
detector fires — they are not a measured detection lead time, which
needs a timed drift injection at landing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-api"))

import app as app_module
import drift_monitor as drift
import prediction_log as log_module
from fastapi.testclient import TestClient

FEATURES = ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"]


def _reference_rows(n=100):
    return [
        {
            "sepal_length_cm": 5.0 + (i % 10) * 0.1,
            "sepal_width_cm": 3.0 + (i % 5) * 0.1,
            "petal_length_cm": 1.5 + (i % 10) * 0.1,
            "petal_width_cm": 0.2 + (i % 5) * 0.05,
        }
        for i in range(n)
    ]


def _current(rows, shift=0.0):
    return [
        {"features": {name: value + shift for name, value in row.items()}}
        for row in rows
    ]


def test_psi_near_zero_for_identical_and_large_for_shifted():
    reference = [float(i) for i in range(100)]
    assert drift.population_stability_index(reference, reference) < 0.01
    assert (
        drift.population_stability_index(reference, [v + 50 for v in reference]) > 0.2
    )


def test_psi_constant_reference():
    assert drift.population_stability_index([1.0] * 30, [1.0] * 30) == 0.0
    assert drift.population_stability_index([1.0] * 30, [2.0] * 30) == 1.0


def test_report_no_drift_when_current_matches_reference():
    rows = _reference_rows()
    report = drift.build_drift_report("iris", FEATURES, rows, _current(rows))
    assert report["dataset_drift"] is False
    assert report["retrain_recommended"] is False
    assert report["drifted_features"] == []
    assert report["reference_rows"] == report["current_rows"] == 100


def test_report_detects_shifted_inputs():
    rows = _reference_rows()
    report = drift.build_drift_report("iris", FEATURES, rows, _current(rows, shift=3.0))
    assert report["dataset_drift"] is True
    assert report["retrain_recommended"] is True
    assert report["drift_share"] >= 0.5
    assert all(stats["psi"] >= 0.2 for stats in report["features"].values())


def test_report_refuses_small_samples_and_missing_features():
    rows = _reference_rows()
    for current in (_current(rows[:5]), [{"features": {"sepal_length_cm": 5.0}}] * 30):
        try:
            drift.build_drift_report("iris", FEATURES, rows, current)
        except ValueError:
            pass
        else:
            raise AssertionError("hollow drift reports must be refused")


def test_reference_provenance_travels_with_report():
    rows = _reference_rows()
    report = drift.build_drift_report(
        "churn",
        FEATURES,
        rows,
        _current(rows),
        reference_metadata={"dataset": "churn", "synthetic": True, "split": "train"},
    )
    assert report["reference"]["synthetic"] is True


def _seed(tmp_path, monkeypatch, current_shift=None, current_n=30):
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "logs" / "p.jsonl"))
    rows = _reference_rows()
    log_module.save_reference(
        tmp_path,
        "iris",
        FEATURES,
        [[row[name] for name in FEATURES] for row in rows],
        {"dataset": "iris", "split": "train"},
    )
    if current_shift is not None:
        for row in _current(rows[:current_n], shift=current_shift):
            log_module.log_prediction(
                tmp_path / "logs" / "p.jsonl", "iris", row["features"], "setosa", 0.9
            )


def test_endpoint_501_without_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "p.jsonl"))
    response = TestClient(app_module.app).get("/drift-report")
    assert response.status_code == 501
    assert response.json()["error"] == "no_reference_data"


def test_endpoint_409_until_enough_predictions_logged(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, current_shift=0.0, current_n=3)
    response = TestClient(app_module.app).get("/drift-report?model=iris")
    assert response.status_code == 409
    assert response.json()["error"] == "insufficient_current_data"
    assert response.json()["current_rows"] == 3


def test_endpoint_reports_drift_and_rejects_unknown_model(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, current_shift=3.0)
    client = TestClient(app_module.app)
    response = client.get("/drift-report?model=iris")
    assert response.status_code == 200
    body = response.json()
    assert body["dataset_drift"] is True
    assert body["retrain_recommended"] is True
    assert body["current_rows"] == 30
    assert client.get("/drift-report?model=nope").status_code == 422
