"""Append-only prediction log + reference data for drift (Day 4).

Day 5's Evidently drift report needs two things to compare: the
distribution the model was trained on (reference data) and the inputs
it has actually served since (the prediction log). This module owns
both files, stdlib-only, so Day 4 adds no new dependency — Evidently
arrives on Day 5 and can read these JSONL rows directly.

Layout, under the models root by default::

    <models>/reference/<model>_reference.jsonl   one training row/line
    <models>/reference/<model>_reference.json    provenance + summary
    <models>/logs/predictions.jsonl              one served input/line

Only model features, the predicted label/probability and the model
version are logged — no personal data, no request metadata. The log
is append-only: rows are never edited or deleted here, so a drift
report can always be reproduced from the file as it stood.
"""

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")


def _check_name(model_name: str) -> str:
    if not _NAME_RE.match(model_name):
        raise ValueError(
            "model_name must start with a lowercase letter and contain "
            "only lowercase letters, digits, '-' or '_'"
        )
    return model_name


def _check_features(features: dict) -> dict:
    if not features:
        raise ValueError("features must not be empty")
    clean = {}
    for name, value in features.items():
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"feature {name!r} must be finite")
        clean[str(name)] = number
    return clean


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_prediction(
    log_path: Path,
    model_name: str,
    features: dict,
    label: str,
    probability: float | None = None,
    model_version: int | None = None,
    timestamp: str | None = None,
) -> dict:
    """Append one served prediction to the JSONL log; return the row."""
    _check_name(model_name)
    if probability is not None and not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    row = {
        "timestamp": timestamp or _now(),
        "model_name": model_name,
        "model_version": model_version,
        "features": _check_features(features),
        "label": label,
        "probability": probability,
    }
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def read_predictions(log_path: Path, model_name: str | None = None) -> list[dict]:
    """All logged rows (optionally for one model), oldest first.

    A missing log reads as empty — no predictions served yet is a
    normal state, not an error. A corrupt line raises, because a
    silently shortened log would understate drift.
    """
    path = Path(log_path)
    if not path.is_file():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"corrupt prediction log line {number}: {exc}") from exc
        if model_name is None or row.get("model_name") == model_name:
            rows.append(row)
    return rows


def summarise_log(log_path: Path) -> dict:
    """Counts per model, without exposing the logged rows themselves."""
    summary: dict = {}
    for row in read_predictions(log_path):
        entry = summary.setdefault(
            row["model_name"], {"predictions": 0, "first_at": None, "last_at": None}
        )
        entry["predictions"] += 1
        entry["first_at"] = entry["first_at"] or row["timestamp"]
        entry["last_at"] = row["timestamp"]
    return summary


def save_reference(
    models_root: Path,
    model_name: str,
    feature_names: list[str],
    rows: list,
    provenance: dict,
) -> dict:
    """Save training rows as the drift reference; return its metadata.

    Only the training split belongs here — held-out rows never trained
    the model, so including them would describe a distribution the
    model did not actually learn from. Re-running training replaces
    the reference, matching the model it was trained beside.
    """
    _check_name(model_name)
    if not rows:
        raise ValueError("reference data must not be empty")
    clean_rows = []
    for row in rows:
        values = [float(v) for v in row]
        if len(values) != len(feature_names):
            raise ValueError("reference row does not match feature_names")
        clean_rows.append(_check_features(dict(zip(feature_names, values))))

    reference_dir = Path(models_root) / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    data_path = reference_dir / f"{model_name}_reference.jsonl"
    data_path.write_text(
        "".join(json.dumps(row) + "\n" for row in clean_rows), encoding="utf-8"
    )
    metadata = {
        "model_name": model_name,
        "feature_names": list(feature_names),
        "rows": len(clean_rows),
        "saved_at": _now(),
        "summary": {
            name: {
                "mean": round(
                    sum(row[name] for row in clean_rows) / len(clean_rows), 6
                ),
                "min": min(row[name] for row in clean_rows),
                "max": max(row[name] for row in clean_rows),
            }
            for name in feature_names
        },
        **provenance,
    }
    (reference_dir / f"{model_name}_reference.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def load_reference(models_root: Path, model_name: str):
    """Return ``(rows, metadata)`` for a saved reference, or None."""
    _check_name(model_name)
    reference_dir = Path(models_root) / "reference"
    data_path = reference_dir / f"{model_name}_reference.jsonl"
    meta_path = reference_dir / f"{model_name}_reference.json"
    if not data_path.is_file() or not meta_path.is_file():
        return None
    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return rows, metadata
