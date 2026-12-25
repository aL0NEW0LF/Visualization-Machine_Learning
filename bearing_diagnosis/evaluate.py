"""Score the saved models on the full run of all 12 bearings.

    python -m bearing_diagnosis.evaluate

Some of these bearings were used for training, so this measures how well the saved
models fit the dataset. See cross_validate.py for scores on unseen bearings.
"""

import argparse

import pandas as pd
from keras.models import load_model
from sklearn.metrics import classification_report

from .config import CLASSES, GROUPS, MODELS_DIR, RESULTS_DIR, bearings_in
from .dataset import load_run, pad
from .model import ARCHITECTURES, predict_labels


def evaluate(architecture: str) -> pd.DataFrame:
    rows = []
    for group in GROUPS:
        bearings = bearings_in(group)
        model = load_model(MODELS_DIR / f"{architecture}_{group}.h5")
        predictions = predict_labels(model, pad([load_run(b) for b in bearings]))
        for bearing, predicted in zip(bearings, predictions, strict=True):
            rows.append((architecture, bearing.name, bearing.label, predicted))
    return pd.DataFrame(rows, columns=["architecture", "bearing", "actual", "predicted"])


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    results = pd.concat([evaluate(name) for name in ARCHITECTURES], ignore_index=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "saved_models.csv", index=False)

    for name, table in results.groupby("architecture", sort=False):
        correct = (table.actual == table.predicted).sum()
        print(f"\n{name}: {correct}/{len(table)} bearings correct")
        print(
            classification_report(
                table.actual, table.predicted, labels=CLASSES, digits=2, zero_division=0
            )
        )


if __name__ == "__main__":
    main()
