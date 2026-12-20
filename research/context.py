"""Offline beat classification on complete, ordered, annotated ECG recordings."""

import numpy as np
from scipy.ndimage import median_filter
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import precision_recall_curve

from pulsewatcher.signal import WINDOW
from research.study import targets


def recording_features(x, center, rate, timing=True):
    """Full-record features. Beat locations are known, beat classes are hidden."""
    if len(x) < 3 or x.shape != (len(center), WINDOW):
        raise ValueError("Supply at least three aligned beats.")
    rr = np.diff(np.asarray(center, dtype=np.float64)) / rate
    if not np.isfinite(rr).all() or np.any(rr <= 0) or not np.isfinite(x).all():
        raise ValueError("Expected finite signals and increasing beat locations.")

    # Relative to the same recording's typical morphology, without selecting
    # reference beats by their labels. Translation cancels in the differences.
    mid = WINDOW // 2
    template = np.median(x, axis=0)
    features = []
    for radius in (13, 35, mid):
        region = slice(mid - radius, mid + radius + 1)
        wave = x[:, region]
        gap = wave - template[region]
        slope = np.diff(wave, axis=1)
        features.extend([np.ptp(wave, axis=1), wave.std(axis=1),
                         np.abs(slope).max(axis=1), np.abs(slope).sum(axis=1),
                         np.abs(gap).mean(axis=1), np.ptp(gap, axis=1),
                         np.abs(np.diff(gap, axis=1)).sum(axis=1)])
    if timing:
        typical = np.median(rr)
        before = np.r_[typical, rr]
        after = np.r_[rr, typical]
        local = median_filter(before, size=17, mode="reflect")
        features.extend([before, after, before / after, before / typical, after / typical,
                         before / local, after / local, (before + after) / local,
                         before / np.r_[typical, before[:-1]], after / np.r_[after[1:], typical]])
    return np.column_stack(features).astype(np.float32)


def features(data, rate, timing=True):
    """Compute templates and timing independently per recording, keeping row order."""
    ids = data["record"]
    out = None
    for record in np.unique(ids):
        rows = np.flatnonzero(ids == record)
        block = recording_features(data["x"][rows], data["center"][rows], rate, timing)
        if out is None:
            out = np.empty((len(ids), block.shape[1]), dtype=np.float32)
        out[rows] = block
    if out is None:
        raise ValueError("Empty recording set.")
    return out


def cutoff(y, scores, minimum_recall=0.80):
    """Maximize validation F1 at the recall floor. study.metrics uses strict >."""
    if np.unique(y).size != 2 or not 0 < minimum_recall <= 1:
        raise ValueError("Need both labels and a valid recall floor.")
    p, r, thresholds = precision_recall_curve(y, scores)
    valid = np.flatnonzero(r[:-1] >= minimum_recall)
    f1 = 2 * p[valid] * r[valid] / (p[valid] + r[valid])
    return float(np.nextafter(thresholds[valid[f1.argmax()]], -np.inf))


def train(data, rate, timing=True):
    model = ExtraTreesClassifier(n_estimators=192, min_samples_leaf=4,
                                 random_state=17, n_jobs=2)
    return model.fit(features(data, rate, timing), targets(data))
