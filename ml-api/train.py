"""Train the Day 2 Iris model for drift-aware-ml-api.

Deterministic stratified split: the held-out rows are never trained on,
so the accuracy written to the metadata is earned, not memorised.
The trained pipeline and its metadata land in ml-api/models/ by
default. Day 4 also saves the 105 training rows as reference data
under models/reference/, the distribution Day 5's drift report
compares served inputs against; held-out rows stay out of it.
"""

import argparse
import json
import pickle
from pathlib import Path

import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prediction_log import save_reference

FEATURE_NAMES = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
]
RANDOM_STATE = 42
TEST_SIZE = 0.3


def train(output_dir: Path) -> dict:
    """Train on the Iris training split; save model + metadata."""
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=iris.target,
    )
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(x_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(x_test)))

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "iris_model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    metadata = {
        "model": "logistic_regression",
        "dataset": "iris",
        "feature_names": FEATURE_NAMES,
        "class_names": [str(name) for name in iris.target_names],
        "train_rows": len(x_train),
        "held_out_rows": len(x_test),
        "held_out_accuracy": accuracy,
        "random_state": RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,
        "reference_rows": len(x_train),
    }
    (output_dir / "iris_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    reference = save_reference(
        output_dir,
        "iris",
        FEATURE_NAMES,
        [list(row) for row in x_train],
        {"dataset": "iris", "split": "train", "random_state": RANDOM_STATE},
    )
    metadata["reference_rows"] = reference["rows"]
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "models",
    )
    args = parser.parse_args()
    metadata = train(args.output_dir)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
