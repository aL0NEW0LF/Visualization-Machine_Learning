import numpy as np
import pytest

from bearing_diagnosis.config import BEARINGS, CLASSES, HEALTHY, bearings_in
from bearing_diagnosis.dataset import load_examples, load_run, pad, to_arrays


def test_pad_keeps_latest_snapshots_last():
    short, long = np.ones((2, 3)), np.arange(18).reshape(6, 3)
    batch = pad([short, long], length=4)
    assert batch.shape == (2, 4, 3)
    assert batch[0, :2].sum() == 0 and (batch[0, 2:] == 1).all()
    np.testing.assert_array_equal(batch[1], long[-4:])


@pytest.mark.parametrize("bearing", BEARINGS, ids=lambda b: b.name)
def test_every_run_is_complete(bearing):
    run = load_run(bearing)
    assert run.shape == ({1: 2156, 2: 984, 3: 6324}[bearing.test], 20 if bearing.test == 1 else 10)
    assert np.isfinite(run).all()


def test_split_phases_cuts_failing_runs_at_the_onset():
    faulty, healthy = load_examples(bearings_in("single_axis"), split_phases=True)
    assert [len(run) for run, _ in faulty] == [984 - 702, 6324 - 6170]
    assert len(healthy) == 8
    assert all(label == HEALTHY for _, label in healthy)


def test_full_runs_are_kept_whole_without_split():
    faulty, healthy = load_examples(bearings_in("dual_axis"), split_phases=False)
    assert [label for _, label in faulty] == ["inner_race", "ball"]
    assert len(healthy) == 2
    x, y = to_arrays(faulty + healthy)
    assert x.shape == (4, 10_000, 20)
    assert [CLASSES[i] for i in y] == ["inner_race", "ball", HEALTHY, HEALTHY]
