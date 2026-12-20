"""Offline classification using waveform shape and local and longer-range timing."""

import numpy as np
from scipy.ndimage import percentile_filter
from sklearn.ensemble import ExtraTreesClassifier

from research.context import recording_features
from research.study import targets


def rhythm_features(beats, center, rate):
    base = recording_features(beats, center, rate)
    gaps = np.diff(np.asarray(center, dtype=np.float64)) / rate
    typical = np.median(gaps)
    before, after = np.r_[typical, gaps], np.r_[gaps, typical]
    columns = []
    # Describe early and late beats relative to both short runs and the whole
    # recording. A local median can itself shift during a run of short intervals.
    for size in (11, 61):
        low, med, high = (percentile_filter(before, q, size=size, mode="reflect")
                          for q in (10, 50, 90))
        spread = np.maximum(high - low, 0.025)
        columns.extend([before / high, after / high, low / high,
                        (med - before) / spread, (after - before) / spread,
                        (before + after) / high])
    high = np.percentile(gaps, 90)
    columns.extend([before / high, after / high, (before + after) / high])
    padded = np.pad(before, (4, 5), mode="edge")
    for offset in (-3, -2, -1, 2, 3, 4):
        other = padded[4 + offset:4 + offset + len(before)]
        columns.extend([before / other, other / high])
    # Shape differences to neighboring beats complement the global template.
    for segment in (slice(25, 75), slice(70, 117), slice(117, 170)):
        wave = beats[:, segment]
        diff = np.abs(np.diff(wave, axis=0)).mean(axis=1)
        columns.extend([np.r_[diff[0], diff], np.r_[diff, diff[-1]],
                        np.ptp(wave, axis=1), np.abs(np.diff(wave, axis=1)).sum(axis=1)])
    return np.column_stack([base, *columns]).astype(np.float32)


def transform(data, rate):
    ids = data["record"]
    orders, blocks = [], []
    for record in np.unique(ids):
        rows = np.flatnonzero(ids == record)
        orders.append(rows)
        blocks.append(rhythm_features(data["x"][rows], data["center"][rows], rate))
    return np.concatenate(blocks)[np.argsort(np.concatenate(orders))]


def fit(blocks):
    vectors, labels = zip(*[(transform(data, rate), targets(data)) for data, rate in blocks])
    model = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=4,
                                 random_state=17, n_jobs=2)
    model.fit(np.concatenate(vectors), np.concatenate(labels))
    model.n_jobs = 1
    return model


def limited_cutoff(scores, labels, budget):
    """Lowest strict cutoff meeting the validation false-positive count limit."""
    negatives = np.asarray(scores)[~labels]
    if not 0 <= budget < len(negatives) or not np.isfinite(scores).all():
        raise ValueError("Invalid scores or false-alarm budget.")
    return float(np.sort(negatives)[-budget - 1])
