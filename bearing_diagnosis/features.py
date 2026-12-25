"""Turn raw one-second vibration snapshots into statistical indicators.

    python -m bearing_diagnosis.features --raw-dir path/to/ims
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURES_DIR, INDICATORS

# Folder names used by the NASA archive (test 3 really is in "4th_test/txt").
RAW_FOLDERS = {1: "1st_test", 2: "2nd_test", 3: "4th_test/txt"}
N_BEARINGS = 4


def compute_indicators(signal: np.ndarray) -> np.ndarray:
    """Return the indicators of each channel, shape (channels, len(INDICATORS)).

    Variance is the sample variance, kurtosis is excess kurtosis.
    """
    n = len(signal)
    maximum, minimum, mean = signal.max(0), signal.min(0), signal.mean(0)
    centred = signal - mean
    m2, m3, m4 = ((centred**k).mean(0) for k in (2, 3, 4))
    variance = m2 * n / (n - 1)
    rms = np.sqrt((signal**2).mean(0))
    return np.stack(
        [
            maximum, minimum, mean, variance, np.sqrt(variance),
            rms, m3 / m2**1.5, m4 / m2**2 - 3, maximum / rms, rms / np.abs(mean),
        ],
        axis=1,
    )


def feature_names(axes: int) -> list[str]:
    if axes == 1:
        return list(INDICATORS)
    return [f"{axis}_{name}" for axis in "xy" for name in INDICATORS]


def process_snapshot(path: Path) -> np.ndarray:
    """Read one snapshot file and return one row of features per bearing."""
    # The first sample is skipped: the saved models were trained on features
    # computed without it.
    signal = pd.read_csv(path, sep="\t", header=None, skiprows=1).to_numpy()
    return compute_indicators(signal).reshape(N_BEARINGS, -1)


def extract_test(folder: Path, workers: int) -> pd.DataFrame:
    """Build the feature table of one run-to-failure test."""
    files = sorted(p for p in folder.iterdir() if p.is_file())
    if not files:
        raise FileNotFoundError(f"No snapshot files in {folder}")
    with ProcessPoolExecutor(workers) as pool:
        rows = np.stack(list(pool.map(process_snapshot, files, chunksize=32)))

    names = feature_names(rows.shape[2] // len(INDICATORS))
    tables = []
    for bearing in range(N_BEARINGS):
        table = pd.DataFrame(rows[:, bearing], columns=names)
        table.insert(0, "timestamp", [p.name for p in files])
        table.insert(0, "bearing", bearing + 1)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, required=True, help="extracted IMS archive")
    parser.add_argument("--out-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for test, folder in RAW_FOLDERS.items():
        table = extract_test(args.raw_dir / folder, args.workers)
        out = args.out_dir / f"test{test}.csv.gz"
        table.to_csv(out, index=False, float_format="%.7g")
        print(f"test {test}: {len(table) // N_BEARINGS} snapshots -> {out}")


if __name__ == "__main__":
    main()
