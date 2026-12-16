"""Day 2 tests: Iris training is deterministic and held-out honest,
/predict serves the trained model, validates input, and still answers
501 when no model file exists. /drift-report stays 501 until Day 4.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-api"))

import app as app_module
import train as train_module
from fastapi.testclient import TestClient


def test_training_writes_model_and_honest_metadata(tmp_path):
    metadata = train_module.train(tmp_path)
    assert (tmp_path / "iris_model.pkl").exists()
    saved = json.loads((tmp_path / "iris_metadata.json").read_text())
    assert saved == metadata
    assert metadata["train_rows"] + metadata["held_out_rows"] == 150
    assert metadata["held_out_rows"] == 45
    assert 0.9 <= metadata["held_out_accuracy"] <= 1.0
    assert metadata["class_names"] == ["setosa", "versicolor", "virginica"]


def test_training_is_deterministic(tmp_path):
    first = train_module.train(tmp_path / "a")
    second = train_module.train(tmp_path / "b")
    assert first["held_out_accuracy"] == second["held_out_accuracy"]


def test_predict_serves_trained_model(tmp_path, monkeypatch):
    train_module.train(tmp_path)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "iris_model.pkl"))
    client = TestClient(app_module.app)
    resp = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "setosa"
    assert body["class_index"] == 0
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-5


def test_predict_without_model_is_honest_501(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pkl"))
    client = TestClient(app_module.app)
    resp = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert resp.status_code == 501
    assert resp.json()["error"] == "model_not_trained"


def test_predict_rejects_wrong_feature_count():
    client = TestClient(app_module.app)
    resp = client.post("/predict", json={"features": [5.1, 3.5, 1.4]})
    assert resp.status_code == 422


def test_predict_rejects_non_positive_features():
    client = TestClient(app_module.app)
    resp = client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0]})
    assert resp.status_code == 422


def test_health_and_drift_report_unchanged():
    client = TestClient(app_module.app)
    assert client.get("/health").json() == {
        "status": "healthy",
        "service": "drift-aware-ml-api",
    }
    resp = client.get("/drift-report")
    assert resp.status_code == 501
    assert resp.json()["error"] == "no_reference_data"
