"""Drift-aware ML API — Day 7: Dockerised service, demo-ready.

/health works. /predict serves the Day 2 Iris pipeline once train.py
has produced ml-api/models/iris_model.pkl (override with MODEL_PATH),
and answers an honest 501 until then. /predict/churn serves the
latest registered churn version from the model registry under
ml-api/models/ (override the root with MODELS_DIR, or point
CHURN_MODEL_PATH at one model file), and GET /models lists what the
registry holds. Day 4 logs every successful prediction — features,
label, probability, model version, no personal data — to an
append-only JSONL log (PREDICTION_LOG_PATH, default
<models>/logs/predictions.jsonl) and adds GET /prediction-log/summary
with per-model counts. Training now also saves its training split as
reference data under <models>/reference/. Day 5 adds the real
GET /drift-report?model=iris|churn: per-feature PSI of the logged
inputs against that reference (stdlib scoring in drift_monitor.py,
Evidently HTML report available from its CLI), answering 501 until
reference data exists and 409 until at least 20 predictions are
logged, because a drift score on a handful of rows is noise. Drift
only recommends a retrain proposal for Day 6's reviewed workflow.
A retrain never swaps a
model silently — the new version is reviewed before it replaces the
old one.
"""

import math
import os
import pickle
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from drift_monitor import MIN_CURRENT_ROWS, build_drift_report
from prediction_log import (
    load_reference,
    log_prediction,
    read_predictions,
    summarise_log,
)
from registry import list_models, load_latest

CLASS_NAMES = ["setosa", "versicolor", "virginica"]
IRIS_FEATURE_NAMES = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
]
CHURN_CLASS_NAMES = ["stay", "churn"]
CHURN_FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets_90d",
    "late_payments_12m",
    "usage_gb_month",
]
MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "iris_model.pkl"

app = FastAPI(title="drift-aware-ml-api", version="0.7.0")
_model_cache: dict = {}


class PredictRequest(BaseModel):
    features: list[float]

    @field_validator("features")
    @classmethod
    def _four_finite_positive(cls, value: list[float]) -> list[float]:
        if len(value) != 4:
            raise ValueError(
                "expected 4 features: sepal length/width, petal length/width (cm)"
            )
        if any(not math.isfinite(v) or v <= 0 for v in value):
            raise ValueError("features must be finite and positive")
        return value


class ChurnRequest(BaseModel):
    tenure_months: float = Field(ge=0, le=600)
    monthly_charges: float = Field(gt=0, le=10000)
    support_tickets_90d: int = Field(ge=0, le=100)
    late_payments_12m: int = Field(ge=0, le=24)
    usage_gb_month: float = Field(ge=0, le=100000)

    def as_features(self) -> list[float]:
        return [getattr(self, name) for name in CHURN_FEATURE_NAMES]


def _load_model_file(path: Path):
    if not path.exists():
        return None
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _model_cache:
        with open(path, "rb") as fh:
            _model_cache[key] = pickle.load(fh)
    return _model_cache[key]


def _load_model():
    return _load_model_file(Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)))


def _load_churn():
    """Return ``(model, version)``; version is None for a direct path."""
    direct = os.environ.get("CHURN_MODEL_PATH")
    if direct:
        model = _load_model_file(Path(direct))
        return (model, None) if model is not None else None
    root = Path(os.environ.get("MODELS_DIR", MODELS_DIR))
    loaded = load_latest(root, "churn")
    if loaded is None:
        return None
    model, metadata = loaded
    return model, metadata.get("version")


def _log_path() -> Path:
    override = os.environ.get("PREDICTION_LOG_PATH")
    if override:
        return Path(override)
    root = Path(os.environ.get("MODELS_DIR", MODELS_DIR))
    return root / "logs" / "predictions.jsonl"


def _log(model_name, features, label, probability, model_version=None) -> bool:
    """Log a served prediction; report success instead of failing it.

    A full disk should not turn a good prediction into a 500, but the
    gap must not be silent either — the response carries ``logged``
    so a caller (and Day 5's drift report) can see the log is short.
    """
    try:
        log_prediction(
            _log_path(),
            model_name,
            features,
            label,
            probability=probability,
            model_version=model_version,
        )
    except (OSError, ValueError):
        return False
    return True


@app.get("/health")
def health():
    return {"status": "healthy", "service": "drift-aware-ml-api"}


@app.get("/models")
def models():
    root = Path(os.environ.get("MODELS_DIR", MODELS_DIR))
    return {"models": list_models(root)}


@app.post("/predict")
def predict(request: PredictRequest):
    model = _load_model()
    if model is None:
        return JSONResponse(
            status_code=501,
            content={
                "error": "model_not_trained",
                "message": "Run ml-api/train.py first — no model file yet.",
            },
        )
    class_index = int(model.predict([request.features])[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = {
            CLASS_NAMES[i]: round(float(p), 6)
            for i, p in enumerate(model.predict_proba([request.features])[0])
        }
    label = CLASS_NAMES[class_index]
    logged = _log(
        "iris",
        dict(zip(IRIS_FEATURE_NAMES, request.features)),
        label,
        probabilities[label] if probabilities else None,
    )
    return {
        "label": label,
        "class_index": class_index,
        "probabilities": probabilities,
        "logged": logged,
    }


@app.post("/predict/churn")
def predict_churn(request: ChurnRequest):
    loaded = _load_churn()
    if loaded is None:
        return JSONResponse(
            status_code=501,
            content={
                "error": "model_not_trained",
                "message": (
                    "Run ml-api/train_churn.py first — "
                    "no churn version in the registry yet."
                ),
            },
        )
    model, version = loaded
    features = request.as_features()
    class_index = int(model.predict([features])[0])
    churn_probability = None
    if hasattr(model, "predict_proba"):
        churn_probability = round(float(model.predict_proba([features])[0][1]), 6)
    label = CHURN_CLASS_NAMES[class_index]
    logged = _log(
        "churn",
        dict(zip(CHURN_FEATURE_NAMES, features)),
        label,
        churn_probability,
        model_version=version,
    )
    return {
        "label": label,
        "class_index": class_index,
        "churn_probability": churn_probability,
        "model_version": version,
        "logged": logged,
    }


@app.get("/prediction-log/summary")
def prediction_log_summary():
    return {"models": summarise_log(_log_path())}


@app.get("/drift-report")
def drift_report(model: str = "iris"):
    if model not in ("iris", "churn"):
        return JSONResponse(
            status_code=422,
            content={
                "error": "unknown_model",
                "message": "model must be 'iris' or 'churn'.",
            },
        )
    root = Path(os.environ.get("MODELS_DIR", MODELS_DIR))
    loaded = load_reference(root, model)
    if loaded is None:
        return JSONResponse(
            status_code=501,
            content={
                "error": "no_reference_data",
                "message": f"No reference data for {model} yet; train first.",
            },
        )
    reference_rows, metadata = loaded
    current_rows = read_predictions(_log_path(), model)
    if len(current_rows) < MIN_CURRENT_ROWS:
        return JSONResponse(
            status_code=409,
            content={
                "error": "insufficient_current_data",
                "message": (
                    f"Only {len(current_rows)} logged {model} predictions; "
                    f"drift needs at least {MIN_CURRENT_ROWS}."
                ),
                "current_rows": len(current_rows),
                "min_current_rows": MIN_CURRENT_ROWS,
            },
        )
    try:
        return build_drift_report(
            model,
            metadata["feature_names"],
            reference_rows,
            current_rows,
            reference_metadata=metadata,
        )
    except ValueError as exc:
        return JSONResponse(
            status_code=409,
            content={"error": "insufficient_data", "message": str(exc)},
        )
