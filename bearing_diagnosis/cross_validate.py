"""Leave-one-bearing-out evaluation: test each bearing on models that never saw it.

    python -m bearing_diagnosis.cross_validate --architecture simple_rnn

The inner race and ball faults each occur on a single bearing. Holding that bearing
out would leave no example of its class to learn from, so those two are not tested.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from keras.utils import set_random_seed

from .config import BEARINGS, HEALTHY, RESULTS_DIR, Bearing, bearings_in
from .dataset import load_examples, load_run, pad, to_arrays
from .model import ARCHITECTURES, build_model, predict_labels


def can_hold_out(bearing: Bearing) -> bool:
    """A fault can only be tested if another bearing in the group shows it too."""
    return bearing.label == HEALTHY or any(
        other.label == bearing.label for other in bearings_in(bearing.group) if other != bearing
    )


def predict_unseen(bearing: Bearing, architecture: str, seed: int) -> str:
    """Train without the given bearing, then return the label predicted for it."""
    settings = ARCHITECTURES[architecture]
    others = [b for b in bearings_in(bearing.group) if b != bearing]
    faulty, healthy = load_examples(others, settings.split_phases)

    # Undersample the healthy class at random: there is no data left to choose with.
    rng = np.random.default_rng(seed)
    n_healthy = min(settings.n_healthy[bearing.group], len(healthy))
    chosen = [healthy[i] for i in rng.choice(len(healthy), n_healthy, replace=False)]

    set_random_seed(seed)
    x, y = to_arrays(faulty + chosen)
    model = build_model(architecture, x.shape[2])
    model.fit(x, y, epochs=settings.epochs[bearing.group], verbose=0)
    return predict_labels(model, pad([load_run(bearing)]))[0]


def main() -> None:
    testable = {b.name: b for b in BEARINGS if can_hold_out(b)}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--bearings", nargs="+", choices=testable, default=list(testable))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, help="default: results/unseen_<architecture>.csv")
    args = parser.parse_args()

    rows = []
    for name in args.bearings:
        for seed in range(args.seeds):
            predicted = predict_unseen(testable[name], args.architecture, seed)
            rows.append((args.architecture, name, seed, testable[name].label, predicted))
            print(*rows[-1], flush=True)

    out = args.out or RESULTS_DIR / f"unseen_{args.architecture}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=["architecture", "bearing", "seed", "actual", "predicted"])
    table.to_csv(out, index=False)
    print(f"{(table.actual == table.predicted).mean():.0%} correct -> {out}")


if __name__ == "__main__":
    main()
