"""Preprocessing shared by the research protocol and inference service."""

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

RATE = 360
WINDOW = 187
HALF = WINDOW // 2


def normalize(windows: np.ndarray) -> np.ndarray:
    windows = np.asarray(windows, dtype=np.float64)
    if not len(windows):
        return np.empty(windows.shape, dtype=np.float32)
    if not np.isfinite(windows).all() or np.max(np.abs(windows)) > 1e12:
        raise ValueError("ECG samples must be finite and within the supported numeric range.")
    span = np.ptp(windows, axis=-1, keepdims=True)
    if np.any(span <= 1e-8):
        raise ValueError("The signal contains a flat or nearly flat beat.")
    return ((windows - windows.min(axis=-1, keepdims=True)) / span).astype(np.float32)


def resample_record(signal: np.ndarray, centers: np.ndarray, rate: int):
    ratio = Fraction(RATE, rate)
    if ratio == 1:
        return signal, centers
    return (
        resample_poly(signal, ratio.numerator, ratio.denominator),
        np.rint(centers * RATE / rate).astype(np.int64),
    )


def extract(signal: np.ndarray, centers: np.ndarray):
    """Return valid normalized windows and a mask aligned with input centers."""
    mask = (centers >= HALF) & (centers + HALF < len(signal))
    indices = centers[mask, None] + np.arange(-HALF, HALF + 1)
    windows = signal[indices]
    valid = (np.isfinite(windows).all(axis=1)
             & (np.max(np.abs(windows), axis=1) <= 1e12)
             & (np.ptp(windows, axis=1) > 1e-8))
    mask[mask] = valid
    return normalize(windows[valid]), mask
