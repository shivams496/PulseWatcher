import numpy as np
import pytest

from pulsewatcher.signal import WINDOW
from research.context import cutoff, features, recording_features
from research.context_study import disjoint, summarize


def example():
    return dict(x=np.random.default_rng(4).random((8, WINDOW)),
                center=np.array([10, 10, 270, 370, 590, 690, 860, 1020]),
                record=np.array(["A", "B"] * 4), symbol=np.array(list("NNNVNAFN")),
                subject=np.array(["1", "2"] * 4))


def test_feature_isolation():
    data = example()
    expected = features(data, 360)
    data["symbol"][:] = "V"
    data["subject"][:] = "X"
    assert np.array_equal(features(data, 360), expected)
    data["x"][1::2] *= 0
    data["center"][1::2] *= 3
    assert np.array_equal(features(data, 360)[::2], expected[::2])


def test_timing_independent_of_original_sample_rate():
    beats = example()["x"]
    seconds = np.arange(len(beats))
    assert np.allclose(recording_features(beats, seconds * 257, 257),
                       recording_features(beats, seconds * 360, 360))
    assert np.array_equal(recording_features(beats, seconds, 1, False),
                          recording_features(beats, seconds**2, 1, False))


def test_bad_order_and_short_inputs():
    for centers in ([5, 8], [5, 8, 8], [5, 8, 3]):
        with pytest.raises(ValueError):
            recording_features(example()["x"][:len(centers)], centers, 360)


def test_validation_rule_counts_ties_under_strict_comparison():
    y = np.array([False, False, True, True, True])
    scores = np.array([0.1, 0.4, 0.4, 0.4, 0.9])
    assert (scores > cutoff(y, scores)).tolist() == [False, True, True, True, True]
    with pytest.raises(ValueError):
        cutoff(~np.zeros(5, dtype=bool), scores)


def test_subject_guard_and_group_denominators():
    data = example()
    with pytest.raises(ValueError, match="overlap"):
        disjoint(data, {"subject": ["2", "3"]})
    point = summarize(data, np.arange(8) / 8, 0.5)
    assert point["groups"] == {"N": [1, 5], "S": [1, 1], "V": [0, 1], "F": [1, 1]}
    assert point["matrix"] == [[4, 1], [1, 2]]
    assert point["patient_bootstrap_95"]["recall"][1] == 1.0
