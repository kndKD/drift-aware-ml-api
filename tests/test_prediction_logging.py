"""Day 4 tests: predictions are logged append-only with no personal
data, training saves its training split (only) as reference data, and
the summary endpoint counts the log without exposing its rows.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-api"))

import app as app_module
import prediction_log as log_module
import train as train_module
import train_churn as train_churn_module
from fastapi.testclient import TestClient

RISKY = {
    "tenure_months": 2,
    "monthly_charges": 120,
    "support_tickets_90d": 6,
    "late_payments_12m": 5,
    "usage_gb_month": 10,
}
SETOSA = {"features": [5.1, 3.5, 1.4, 0.2]}


def test_log_is_append_only_and_filters_by_model(tmp_path):
    path = tmp_path / "logs" / "predictions.jsonl"
    assert log_module.read_predictions(path) == []
    log_module.log_prediction(
        path, "iris", {"sepal_length_cm": 5.1}, "setosa", probability=0.99
    )
    log_module.log_prediction(
        path, "churn", {"tenure_months": 2}, "churn", 0.8, model_version=1
    )
    rows = log_module.read_predictions(path)
    assert [row["model_name"] for row in rows] == ["iris", "churn"]
    assert rows[1]["model_version"] == 1
    assert log_module.read_predictions(path, "iris")[0]["label"] == "setosa"
    summary = log_module.summarise_log(path)
    assert summary["iris"]["predictions"] == 1
    assert summary["churn"]["first_at"] <= summary["churn"]["last_at"]


def test_log_rejects_bad_input_and_corrupt_lines(tmp_path):
    path = tmp_path / "predictions.jsonl"
    for call in (
        lambda: log_module.log_prediction(path, "../x", {"a": 1}, "y"),
        lambda: log_module.log_prediction(path, "iris", {}, "y"),
        lambda: log_module.log_prediction(path, "iris", {"a": float("inf")}, "y"),
        lambda: log_module.log_prediction(path, "iris", {"a": 1}, "y", 1.5),
    ):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid log rows must be rejected")
    path.write_text('{"model_name": "iris"}\nnot json\n')
    try:
        log_module.read_predictions(path)
    except ValueError as exc:
        assert "line 2" in str(exc)
    else:
        raise AssertionError("a corrupt log line must not be skipped silently")


def test_iris_training_saves_training_split_as_reference(tmp_path):
    metadata = train_module.train(tmp_path)
    assert metadata["reference_rows"] == metadata["train_rows"] == 105
    rows, reference = log_module.load_reference(tmp_path, "iris")
    assert len(rows) == 105
    assert reference["dataset"] == "iris"
    assert reference["split"] == "train"
    assert set(rows[0]) == set(train_module.FEATURE_NAMES)
    for name in train_module.FEATURE_NAMES:
        stats = reference["summary"][name]
        assert stats["min"] <= stats["mean"] <= stats["max"]
    assert log_module.load_reference(tmp_path, "churn") is None


def test_churn_training_saves_synthetic_reference(tmp_path):
    entry = train_churn_module.train(tmp_path)
    assert entry["reference_rows"] == entry["train_rows"] == 840
    rows, reference = log_module.load_reference(tmp_path, "churn")
    assert len(rows) == 840
    assert reference["synthetic"] is True
    assert reference["model_version"] == entry["version"] == 1
    assert set(rows[0]) == set(train_churn_module.FEATURE_NAMES)


def test_predictions_are_logged_and_summarised(tmp_path, monkeypatch):
    train_module.train(tmp_path)
    train_churn_module.train(tmp_path)
    monkeypatch.delenv("CHURN_MODEL_PATH", raising=False)
    monkeypatch.delenv("PREDICTION_LOG_PATH", raising=False)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "iris_model.pkl"))
    client = TestClient(app_module.app)

    iris = client.post("/predict", json=SETOSA)
    assert iris.status_code == 200
    assert iris.json()["logged"] is True
    churn = client.post("/predict/churn", json=RISKY)
    assert churn.status_code == 200
    assert churn.json()["logged"] is True

    log_path = tmp_path / "logs" / "predictions.jsonl"
    rows = log_module.read_predictions(log_path)
    assert [row["model_name"] for row in rows] == ["iris", "churn"]
    assert rows[0]["features"]["petal_length_cm"] == 1.4
    assert rows[1]["model_version"] == 1
    # Features and outcome only — nothing identifying a caller.
    assert set(rows[0]) == {
        "timestamp",
        "model_name",
        "model_version",
        "features",
        "label",
        "probability",
    }
    summary = client.get("/prediction-log/summary").json()["models"]
    assert summary["iris"]["predictions"] == 1
    assert summary["churn"]["predictions"] == 1


def test_failed_predictions_are_not_logged(tmp_path, monkeypatch):
    monkeypatch.delenv("CHURN_MODEL_PATH", raising=False)
    monkeypatch.delenv("PREDICTION_LOG_PATH", raising=False)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pkl"))
    client = TestClient(app_module.app)
    assert client.post("/predict", json=SETOSA).status_code == 501
    assert client.post("/predict/churn", json=RISKY).status_code == 501
    assert client.get("/prediction-log/summary").json() == {"models": {}}
    assert not (tmp_path / "logs" / "predictions.jsonl").exists()


def test_logging_failure_is_reported_not_hidden(tmp_path, monkeypatch):
    train_churn_module.train(tmp_path)
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the log directory should be")
    monkeypatch.delenv("CHURN_MODEL_PATH", raising=False)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(blocked / "predictions.jsonl"))
    client = TestClient(app_module.app)
    resp = client.post("/predict/churn", json=RISKY)
    assert resp.status_code == 200
    assert resp.json()["logged"] is False


def test_drift_report_honest_501_until_trained():
    client = TestClient(app_module.app)
    resp = client.get("/drift-report")
    assert resp.status_code == 501
    assert resp.json()["error"] == "no_reference_data"
    assert "train first" in resp.json()["message"]
