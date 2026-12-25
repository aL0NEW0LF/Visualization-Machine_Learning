"""Load feature sequences and assemble training sets."""

from functools import cache

import numpy as np
import pandas as pd

from .config import CLASSES, FEATURES_DIR, HEALTHY, SEQUENCE_LENGTH, Bearing


@cache
def _load_test(test: int) -> dict[int, np.ndarray]:
    table = pd.read_csv(FEATURES_DIR / f"test{test}.csv.gz")
    return {
        number: rows.drop(columns=["bearing", "timestamp"]).to_numpy("float32")
        for number, rows in table.groupby("bearing")
    }


def load_run(bearing: Bearing) -> np.ndarray:
    """Return the full run of a bearing, shape (snapshots, features)."""
    return _load_test(bearing.test)[bearing.number]


def load_examples(bearings: list[Bearing], split_phases: bool) -> tuple[list, list]:
    """Return (faulty, healthy) lists of (sequence, label) training examples.

    With split_phases, a failing bearing gives two examples: the snapshots before
    the fault onset count as healthy, and the ones after it as faulty.
    """
    faulty, healthy = [], []
    for bearing in bearings:
        run = load_run(bearing)
        if bearing.label == HEALTHY:
            healthy.append((run, HEALTHY))
        elif split_phases:
            healthy.append((run[: bearing.fault_onset], HEALTHY))
            faulty.append((run[bearing.fault_onset :], bearing.label))
        else:
            faulty.append((run, bearing.label))
    return faulty, healthy


def pad(sequences: list[np.ndarray], length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Left-pad with zeros so that the most recent snapshot is always last."""
    batch = np.zeros((len(sequences), length, sequences[0].shape[1]), dtype="float32")
    for row, sequence in zip(batch, sequences, strict=True):
        sequence = sequence[-length:]
        row[length - len(sequence) :] = sequence
    return batch


def to_arrays(examples: list) -> tuple[np.ndarray, np.ndarray]:
    sequences, labels = zip(*examples, strict=True)
    return pad(list(sequences)), np.array([CLASSES.index(label) for label in labels])
