"""Train the Day 3 Churn model and register it as a new version.

There is no real churn dataset in this repo and the budget is zero,
so the training data is synthetic: generated here from a known,
documented rule with a fixed seed. That makes the pipeline honest
and reproducible, but every metric below describes the synthetic
distribution only — it is not a claim about real customers. Swap
``generate_synthetic_churn`` for a real export later and the rest of
the pipeline (split, metrics, registry) stays the same.

The trained pipeline is saved through the Day 3 registry as
``models/churn/v<next>/``; registering never overwrites a version
that already exists. Day 4 also saves the 840 synthetic training
rows as reference data under ``models/reference/``, labelled
synthetic there too, for Day 5's drift comparison.
"""

import argparse
import json
import math
import random
from pathlib import Path

import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prediction_log import save_reference
from registry import register_model

FEATURE_NAMES = [
    "tenure_months",
    "monthly_charges",
    "support_tickets_90d",
    "late_payments_12m",
    "usage_gb_month",
]
CLASS_NAMES = ["stay", "churn"]
RANDOM_STATE = 42
TEST_SIZE = 0.3
SYNTHETIC_ROWS = 1200


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def generate_synthetic_churn(rows: int = SYNTHETIC_ROWS, seed: int = 42):
    """Deterministic synthetic churn rows: ``(features, labels)``.

    Churn probability rises with monthly charges, support tickets and
    late payments, and falls with tenure and usage. Labels are drawn
    from that probability, so the model has real signal to learn but
    cannot memorise a perfect rule.
    """
    if rows < 100:
        raise ValueError("need at least 100 rows for a stratified split")
    rng = random.Random(seed)
    features, labels = [], []
    for _ in range(rows):
        tenure = round(rng.uniform(0, 72), 1)
        charges = round(min(140.0, max(15.0, rng.gauss(70, 25))), 2)
        tickets = min(10, max(0, round(rng.gauss(1.5, 1.6))))
        late = min(8, max(0, round(rng.gauss(1.0, 1.4))))
        usage = round(min(500.0, max(0.0, rng.gauss(120, 80))), 1)
        logit = (
            -2.2
            - 0.035 * tenure
            + 0.022 * charges
            + 0.55 * tickets
            + 0.45 * late
            - 0.004 * usage
        )
        labels.append(1 if rng.random() < _sigmoid(logit) else 0)
        features.append([tenure, charges, tickets, late, usage])
    return features, labels


def train(models_root: Path) -> dict:
    """Train on synthetic churn; register and return the entry."""
    features, labels = generate_synthetic_churn()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metadata = {
        "model": "logistic_regression",
        "dataset": "synthetic_churn",
        "synthetic": True,
        "synthetic_note": (
            "Generated in train_churn.py from a documented rule; "
            "metrics describe the synthetic distribution only."
        ),
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "train_rows": len(x_train),
        "held_out_rows": len(x_test),
        "held_out_churn_rate": round(sum(y_test) / len(y_test), 6),
        "held_out_accuracy": float(accuracy_score(y_test, predicted)),
        "held_out_precision": float(
            precision_score(y_test, predicted, zero_division=0)
        ),
        "held_out_recall": float(recall_score(y_test, predicted, zero_division=0)),
        "held_out_f1": float(f1_score(y_test, predicted, zero_division=0)),
        "held_out_roc_auc": float(roc_auc_score(y_test, probabilities)),
        "random_state": RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,
        "reference_rows": len(x_train),
    }
    entry = register_model(models_root, "churn", model, metadata)
    reference = save_reference(
        models_root,
        "churn",
        FEATURE_NAMES,
        x_train,
        {
            "dataset": "synthetic_churn",
            "synthetic": True,
            "split": "train",
            "random_state": RANDOM_STATE,
            "model_version": entry["version"],
        },
    )
    entry["reference_rows"] = reference["rows"]
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models",
    )
    args = parser.parse_args()
    print(json.dumps(train(args.models_dir), indent=2))


if __name__ == "__main__":
    main()
