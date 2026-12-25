"""The two recurrent classifiers compared in this project."""

from dataclasses import dataclass

import numpy as np
from keras.layers import LSTM, Dense, SimpleRNN
from keras.models import Sequential

from .config import CLASSES


@dataclass(frozen=True)
class Architecture:
    layer: type
    epochs: dict[str, int]
    # Whether failing runs are cut into a healthy and a faulty phase for training.
    split_phases: bool
    # Number of healthy examples drawn for each group, to balance the classes.
    n_healthy: dict[str, int]


N_HEALTHY = {"single_axis": 2, "dual_axis": 1}

ARCHITECTURES = {
    "simple_rnn": Architecture(
        SimpleRNN, {"single_axis": 20, "dual_axis": 40}, split_phases=True, n_healthy=N_HEALTHY
    ),
    "lstm": Architecture(
        LSTM, {"single_axis": 40, "dual_axis": 40}, split_phases=False, n_healthy=N_HEALTHY
    ),
}


def build_model(architecture: str, n_features: int) -> Sequential:
    model = Sequential(
        [
            ARCHITECTURES[architecture].layer(64, input_shape=(None, n_features)),
            Dense(len(CLASSES), activation="softmax"),
        ]
    )
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def predict_labels(model: Sequential, x: np.ndarray) -> list[str]:
    return [CLASSES[i] for i in model.predict(x, verbose=0).argmax(axis=1)]
