"""Day 3 tests: synthetic churn training is deterministic and labelled
synthetic, the registry versions without overwriting, and the API
serves the latest churn version (or an honest 501 before training).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml-api"))

import app as app_module
import registry as registry_module
import train_churn as train_churn_module
from fastapi.testclient import TestClient

RISKY = {
    "tenure_months": 2,
    "monthly_charges": 120,
    "support_tickets_90d": 6,
    "late_payments_12m": 5,
    "usage_gb_month": 10,
}
LOYAL = {
    "tenure_months": 60,
    "monthly_charges": 35,
    "support_tickets_90d": 0,
    "late_payments_12m": 0,
    "usage_gb_month": 300,
}


def test_synthetic_churn_is_deterministic_and_labelled(tmp_path):
    first = train_churn_module.train(tmp_path)
    assert first["synthetic"] is True
    assert first["dataset"] == "synthetic_churn"
    assert first["train_rows"] + first["held_out_rows"] == 1200
    assert first["held_out_rows"] == 360
    assert 0.0 < first["held_out_churn_rate"] < 1.0
    for metric in (
        "held_out_accuracy",
        "held_out_precision",
        "held_out_recall",
        "held_out_f1",
        "held_out_roc_auc",
    ):
        assert 0.0 <= first[metric] <= 1.0
    # The generating rule is learnable: better than a coin flip.
    assert first["held_out_roc_auc"] > 0.7


def test_registry_versions_without_overwriting(tmp_path):
    first = train_churn_module.train(tmp_path)
    v1_metadata = tmp_path / "churn" / "v1" / "metadata.json"
    v1_before = v1_metadata.read_text()
    second = train_churn_module.train(tmp_path)

    assert (first["version"], second["version"]) == (1, 2)
    assert v1_metadata.read_text() == v1_before
    assert json.loads(v1_before)["version"] == 1
    assert registry_module.list_versions(tmp_path, "churn") == [1, 2]
    assert registry_module.list_models(tmp_path) == {
        "churn": {"latest": 2, "versions": [1, 2]}
    }
    model, metadata = registry_module.load_latest(tmp_path, "churn")
    assert metadata["version"] == 2
    assert model is not None
    # Same seed, same data: retraining reproduces the same metrics.
    assert first["held_out_accuracy"] == second["held_out_accuracy"]


def test_registry_rejects_bad_names_and_ignores_incomplete(tmp_path):
    assert registry_module.list_models(tmp_path / "missing") == {}
    assert registry_module.load_latest(tmp_path, "churn") is None
    incomplete = tmp_path / "churn" / "v1"
    incomplete.mkdir(parents=True)
    (incomplete / "metadata.json").write_text("{}")
    assert registry_module.list_versions(tmp_path, "churn") == []
    try:
        registry_module.register_model(tmp_path, "../escape", object(), {})
    except ValueError:
        pass
    else:
        raise AssertionError("path-like model names must be rejected")


def test_churn_endpoint_serves_latest_version(tmp_path, monkeypatch):
    train_churn_module.train(tmp_path)
    train_churn_module.train(tmp_path)
    monkeypatch.delenv("CHURN_MODEL_PATH", raising=False)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    client = TestClient(app_module.app)

    risky = client.post("/predict/churn", json=RISKY)
    assert risky.status_code == 200
    assert risky.json()["model_version"] == 2
    loyal = client.post("/predict/churn", json=LOYAL)
    assert loyal.status_code == 200
    # The documented rule: risky profile churns more readily.
    assert risky.json()["churn_probability"] > loyal.json()["churn_probability"]
    assert 0.0 <= loyal.json()["churn_probability"] <= 1.0
    assert client.get("/models").json() == {
        "models": {"churn": {"latest": 2, "versions": [1, 2]}}
    }


def test_churn_endpoint_without_model_is_honest_501(tmp_path, monkeypatch):
    monkeypatch.delenv("CHURN_MODEL_PATH", raising=False)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    client = TestClient(app_module.app)
    resp = client.post("/predict/churn", json=RISKY)
    assert resp.status_code == 501
    assert resp.json()["error"] == "model_not_trained"
    assert client.get("/models").json() == {"models": {}}


def test_churn_endpoint_validates_input(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    client = TestClient(app_module.app)
    bad = dict(RISKY, monthly_charges=-5)
    assert client.post("/predict/churn", json=bad).status_code == 422
    missing = {k: v for k, v in RISKY.items() if k != "tenure_months"}
    assert client.post("/predict/churn", json=missing).status_code == 422


def test_health_and_drift_report_unchanged():
    client = TestClient(app_module.app)
    assert client.get("/health").json() == {
        "status": "healthy",
        "service": "drift-aware-ml-api",
    }
    resp = client.get("/drift-report")
    assert resp.status_code == 501
    assert resp.json()["error"] == "no_reference_data"
