"""Versioned model registry for drift-aware-ml-api (Day 3).

Layout under the models root (default ``ml-api/models/``)::

    <model_name>/v<version>/model.pkl
    <model_name>/v<version>/metadata.json

Registering always creates the next version and never overwrites an
existing one, so a retrain proposal (Day 6) can sit beside the model
that is currently serving until a human promotes it. The directory
tree is the source of truth — there is no separate index file to drift
out of sync with the files on disk.

Only load registry files this project produced: ``model.pkl`` is a
pickle, and unpickling a file from an untrusted source is unsafe.
"""

import json
import pickle
import re
from pathlib import Path

_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_VERSION_RE = re.compile(r"^v([1-9][0-9]*)$")


def _check_name(model_name: str) -> str:
    if not _NAME_RE.match(model_name):
        raise ValueError(
            "model_name must start with a lowercase letter and contain "
            "only lowercase letters, digits, '-' or '_'"
        )
    return model_name


def list_versions(models_root: Path, model_name: str) -> list[int]:
    """Complete versions of one model, ascending. Incomplete dirs ignored."""
    _check_name(model_name)
    model_dir = Path(models_root) / model_name
    if not model_dir.is_dir():
        return []
    versions = []
    for entry in model_dir.iterdir():
        match = _VERSION_RE.match(entry.name)
        if not match or not entry.is_dir():
            continue
        if (entry / "model.pkl").is_file() and (entry / "metadata.json").is_file():
            versions.append(int(match.group(1)))
    return sorted(versions)


def list_models(models_root: Path) -> dict:
    """Every registered model with its versions and latest version."""
    root = Path(models_root)
    if not root.is_dir():
        return {}
    models = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not _NAME_RE.match(entry.name):
            continue
        versions = list_versions(root, entry.name)
        if versions:
            models[entry.name] = {
                "latest": versions[-1],
                "versions": versions,
            }
    return models


def register_model(models_root: Path, model_name: str, model, metadata: dict) -> dict:
    """Save ``model`` as the next version; return its registry entry.

    Existing versions are never overwritten: the new directory is
    created with ``exist_ok=False``, so a clash fails loudly instead
    of silently replacing a model someone may be serving.
    """
    _check_name(model_name)
    root = Path(models_root)
    versions = list_versions(root, model_name)
    version = versions[-1] + 1 if versions else 1
    version_dir = root / model_name / f"v{version}"
    version_dir.mkdir(parents=True, exist_ok=False)

    entry = dict(metadata)
    entry["model_name"] = model_name
    entry["version"] = version
    with open(version_dir / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    (version_dir / "metadata.json").write_text(
        json.dumps(entry, indent=2) + "\n", encoding="utf-8"
    )
    return entry


def load_latest(models_root: Path, model_name: str):
    """Return ``(model, metadata)`` for the latest version, or None."""
    versions = list_versions(models_root, model_name)
    if not versions:
        return None
    version_dir = Path(models_root) / model_name / f"v{versions[-1]}"
    with open(version_dir / "model.pkl", "rb") as fh:
        model = pickle.load(fh)
    metadata = json.loads((version_dir / "metadata.json").read_text(encoding="utf-8"))
    return model, metadata
