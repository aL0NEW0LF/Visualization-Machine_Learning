import pytest
from keras.models import load_model

from bearing_diagnosis import cross_validate
from bearing_diagnosis.config import BEARINGS, GROUPS, MODELS_DIR, bearings_in
from bearing_diagnosis.dataset import load_run, pad
from bearing_diagnosis.model import ARCHITECTURES, build_model, predict_labels

EXPECTED_ERRORS = {"lstm": [], "simple_rnn": ["T1-B1"]}


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_saved_models_reproduce_reported_results(architecture):
    errors = []
    for group in GROUPS:
        bearings = bearings_in(group)
        model = load_model(MODELS_DIR / f"{architecture}_{group}.h5")
        predictions = predict_labels(model, pad([load_run(b) for b in bearings]))
        errors += [b.name for b, p in zip(bearings, predictions, strict=True) if p != b.label]
    assert errors == EXPECTED_ERRORS[architecture]


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("group, n_features", [("single_axis", 10), ("dual_axis", 20)])
def test_built_models_have_the_saved_shape(architecture, group, n_features):
    saved = load_model(MODELS_DIR / f"{architecture}_{group}.h5")
    built = build_model(architecture, n_features)
    assert [w.shape for w in built.weights] == [w.shape for w in saved.weights]


def test_faults_seen_on_one_bearing_only_are_not_held_out():
    skipped = [b.name for b in BEARINGS if not cross_validate.can_hold_out(b)]
    assert skipped == ["T1-B3", "T1-B4"]


def test_held_out_bearing_never_reaches_training(monkeypatch):
    target = next(b for b in BEARINGS if b.name == "T2-B1")
    seen = []

    def spy(bearings, split_phases):
        seen.extend(bearings)
        raise InterruptedError

    monkeypatch.setattr(cross_validate, "load_examples", spy)
    with pytest.raises(InterruptedError):
        cross_validate.predict_unseen(target, "simple_rnn", seed=0)
    assert target not in seen and len(seen) == 7
