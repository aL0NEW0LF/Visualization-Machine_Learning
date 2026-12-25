import numpy as np
import pytest
from scipy import stats

from bearing_diagnosis.config import INDICATORS
from bearing_diagnosis.features import compute_indicators, feature_names, process_snapshot


@pytest.fixture
def signal():
    return np.random.default_rng(0).normal(0.1, 0.5, size=(2000, 4))


def test_indicators_match_reference_implementations(signal):
    result = compute_indicators(signal)
    rms = np.sqrt(np.mean(signal**2, axis=0))
    expected = {
        "max": signal.max(axis=0),
        "min": signal.min(axis=0),
        "mean": signal.mean(axis=0),
        "var": signal.var(axis=0, ddof=1),
        "std": signal.std(axis=0, ddof=1),
        "rms": rms,
        "skewness": stats.skew(signal),
        "kurtosis": stats.kurtosis(signal),
        "crest_factor": signal.max(axis=0) / rms,
        "form_factor": rms / np.abs(signal.mean(axis=0)),
    }
    for column, name in enumerate(INDICATORS):
        np.testing.assert_allclose(result[:, column], expected[name], err_msg=name)


@pytest.mark.parametrize("channels, features", [(4, 10), (8, 20)])
def test_snapshot_gives_one_row_per_bearing(tmp_path, channels, features):
    signal = np.random.default_rng(1).normal(size=(50, channels))
    path = tmp_path / "2004.02.12.10.32.39"
    np.savetxt(path, signal, delimiter="\t")

    rows = process_snapshot(path)

    assert rows.shape == (4, features)
    # Bearing 2 starts at channel 1 with one axis and at channel 2 with two.
    assert rows[1, 0] == pytest.approx(signal[1:, channels // 4].max())


def test_feature_names_match_width():
    assert len(feature_names(axes=1)) == 10
    assert feature_names(axes=2)[10] == "y_max"
