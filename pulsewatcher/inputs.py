"""Parse bounded UTF-8 CSV and preserve the semantics of uploaded signals."""

import csv
from dataclasses import dataclass
import io

import numpy as np

from pulsewatcher.signal import RATE, WINDOW, extract, normalize, resample_record

MAX_BYTES = 2 * 1024 * 1024
MAX_SAMPLES = 60_000
MAX_BEATS = 200
SINGLE_MAX = 4096


@dataclass(frozen=True)
class SignalBatch:
    windows: np.ndarray
    positions: np.ndarray
    kind: str
    input_samples: int
    rate: int | None = None
    intervals_ms: tuple[float, ...] = ()
    omitted: int = 0


def parse_csv(body: bytes, rate: int | None) -> SignalBatch:
    if len(body) > MAX_BYTES:
        raise ValueError("The CSV exceeds 2 MiB.")
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("Save the signal as a UTF-8 CSV.") from None
    rows = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        first = next(rows, [])
        labels = [col.strip().lower() for col in first]
        continuous = labels == ["ecg", "peak"]
        return _parse_rows(rows, first, labels, continuous, rate)
    except csv.Error:
        raise ValueError("Invalid CSV formatting.") from None


def _parse_rows(rows, first, labels, continuous, rate):
    if not first:
        raise ValueError("The CSV is empty.")
    if not continuous and len(first) != 1:
        raise ValueError("Use one ECG column, or the exact header ecg,peak for a recording.")
    if continuous and (rate is None or not 100 <= rate <= 1000):
        raise ValueError("Enter the recording sample rate between 100 and 1000 Hz.")
    if not continuous and rate is not None:
        raise ValueError("Sample rate applies to annotated recordings only.")
    ecg, peaks = [], []
    if not continuous and labels[0] not in {"ecg", "amplitude", "signal", "value"}:
        ecg.append(_sample(first[0], 1))

    for line, row in enumerate(rows, 2):
        if len(row) != (2 if continuous else 1):
            raise ValueError(f"Missing or unexpected columns on CSV row {line}.")
        if len(ecg) >= (MAX_SAMPLES if continuous else SINGLE_MAX):
            cap = MAX_SAMPLES if continuous else SINGLE_MAX
            raise ValueError(f"The input exceeds the {cap:,}-sample limit.")
        if continuous:
            marker = row[1].strip()
            if marker not in {"0", "1"}:
                raise ValueError(f"Use 0 or 1 for the peak marker on CSV row {line}.")
            if marker == "1":
                peaks.append(len(ecg))
                if len(peaks) > MAX_BEATS:
                    raise ValueError(f"At most {MAX_BEATS} marked peaks are supported.")
        ecg.append(_sample(row[0], line))

    values = np.asarray(ecg, dtype=np.float64)
    if not continuous:
        if len(values) < 10:
            raise ValueError("Provide at least 10 samples from one centered beat.")
        positions = np.linspace(0, len(values) - 1, WINDOW)
        window = normalize(np.interp(positions, np.arange(len(values)), values)[None, :])
        return SignalBatch(window, np.array([0]), "beat", len(values))

    if not peaks:
        raise ValueError("Mark at least one reviewed R peak in the peak column.")
    original = np.array(peaks, dtype=np.int64)
    resampled, centers = resample_record(values, original, rate)
    windows, valid = extract(resampled, centers)
    if not len(windows):
        raise ValueError("No marked peak has a complete, non-flat beat window.")
    intervals = tuple(np.diff(original) * 1000.0 / rate)
    return SignalBatch(windows, original[valid], "recording", len(values), rate,
                       intervals, int((~valid).sum()))


def _sample(cell, line):
    if len(cell) > 64:
        raise ValueError(f"Invalid ECG value on CSV row {line}.")
    try:
        value = float(cell)
    except ValueError:
        raise ValueError(f"Invalid ECG value on CSV row {line}.") from None
    if not np.isfinite(value) or abs(value) > 1e12:
        raise ValueError(f"ECG value is non-finite or outside the supported range on row {line}.")
    return value


def timing(batch: SignalBatch):
    if batch.kind != "recording":
        return None
    rr = np.array(batch.intervals_ms)
    return {
        "rr_ms": rr.tolist(),
        "median_rr_ms": float(np.median(rr)) if len(rr) else None,
        "median_bpm": float(60_000 / np.median(rr)) if len(rr) >= 2 else None,
        "duration_s": (batch.input_samples - 1) / batch.rate,
        "input_rate": batch.rate,
        "model_rate": RATE,
        "marked_peaks": len(batch.windows) + batch.omitted,
    }
