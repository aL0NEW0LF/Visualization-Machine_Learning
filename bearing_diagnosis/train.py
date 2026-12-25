"""Train the final models, trying every way to undersample the healthy class.

    python -m bearing_diagnosis.train --architecture lstm --group dual_axis
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from keras.utils import set_random_seed

from .config import GROUPS, MODELS_DIR, bearings_in
from .dataset import load_examples, to_arrays
from .model import ARCHITECTURES, build_model


def train_best(architecture: str, group: str, seed: int = 0):
    """Train one model per combination of healthy runs and keep the best one.

    The best model has the lowest training loss averaged over the epochs. There is
    no validation set, so this ranks how easily a combination is fitted and says
    nothing about unseen bearings; see cross_validate.py for that.
    """
    settings = ARCHITECTURES[architecture]
    faulty, healthy = load_examples(bearings_in(group), settings.split_phases)
    subsets = list(combinations(healthy, settings.n_healthy[group]))

    best_loss, best_model = np.inf, None
    for i, subset in enumerate(subsets, 1):
        set_random_seed(seed)
        x, y = to_arrays(faulty + list(subset))
        model = build_model(architecture, x.shape[2])
        history = model.fit(x, y, epochs=settings.epochs[group], verbose=0).history
        loss = float(np.mean(history["loss"]))
        print(f"{architecture} {group} {i}/{len(subsets)}: mean loss {loss:.3f}", flush=True)
        if loss < best_loss:
            best_loss, best_model = loss, model
    return best_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.architecture}_{args.group}.h5"
    train_best(args.architecture, args.group, args.seed).save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
