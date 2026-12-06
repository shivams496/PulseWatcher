import numpy as np

from pulsewatcher.signal import HALF, RATE, WINDOW, extract, normalize, resample_record
from research.dataset import SPLITS, check_partition, drop_cross_split_duplicates, subject
from research.study import operating_point, targets


def test_subjects_and_records_are_disjoint():
    check_partition()
    assert subject("201") == subject("202")
    assert all(("201" in records) == ("202" in records) for records in SPLITS.values())


def test_duplicate_removal_symmetric_and_preserves_metadata():
    train = {"x": np.array([[0., 1.], [2., 3.]]), "symbol": np.array(["N", "V"])}
    test = {"x": np.array([[4., 5.], [0., 1.]]), "symbol": np.array(["A", "N"])}
    splits = {"train": train, "test": test}
    assert drop_cross_split_duplicates(splits) == {"train": 1, "test": 1}
    assert splits["train"]["symbol"].tolist() == ["V"]
    assert splits["test"]["symbol"].tolist() == ["A"]


def test_window_alignment_and_normalization():
    source = np.arange(2 * WINDOW, dtype=float)
    centers = np.array([HALF - 1, HALF, len(source) - HALF - 1, len(source) - HALF])
    windows, valid = extract(source, centers)
    assert valid.tolist() == [False, True, True, False]
    assert windows.shape == (2, WINDOW)
    assert np.allclose(windows[0], np.linspace(0, 1, WINDOW))
    assert windows[0, HALF] == .5


def test_rational_pitch_and_alignment():
    source = np.sin(2 * np.pi * np.arange(257) / 257)
    samples, centers = resample_record(source, np.array([128]), 257)
    assert len(samples) == RATE
    assert centers.tolist() == [179]
    assert abs(samples[90] - 1) < .002


def test_label_policy_and_strict_threshold():
    assert targets({"symbol": ["N", "L", "R", "e", "A", "V", "F"]}).tolist() == (
        [False, False, False, False, True, True, True])
    point = operating_point(np.array([False, False, True, True]),
                            np.array([0.1, 0.2, 0.2, 0.3]), 0.2)
    assert point["matrix"] == [[2, 0], [1, 1]]
    assert point["recall"] == .5


def test_bad_windows_never_reach_normalization():
    windows, mask = extract(np.zeros(WINDOW), np.array([HALF]))
    assert windows.shape == (0, WINDOW)
    assert not mask[0]
    with np.testing.assert_raises(ValueError):
        normalize(np.array([[0, np.nan]]))
