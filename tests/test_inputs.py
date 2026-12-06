import numpy as np
import pytest

from pulsewatcher.inputs import MAX_BYTES, parse_csv, timing
from pulsewatcher.signal import WINDOW


@pytest.mark.parametrize("head", ["", "ecg\n", "\ufeffamplitude\n"])
def test_single_beat_csv_preserves_numeric_first_row(head):
    x = np.sin(np.linspace(0, 2 * np.pi, WINDOW))
    result = parse_csv((head + "\n".join(map(str, x))).encode(), None)
    assert result.windows.shape == (1, WINDOW)
    assert result.input_samples == WINDOW
    assert result.windows.max() == 1
    assert result.windows.min() == 0
    assert timing(result) is None


@pytest.mark.parametrize("raw,pattern", [
    (b"", "empty"), (b"nope\n", "Invalid ECG"), (b"1,2\n", "exact header"),
    (b"ecg\n3\nnan\n", "non-finite"), (b"ecg\n1\n\n2\n", "Missing"),
    (b"1\n" * 15, "flat"), (b"ecg\n3\n", "at least 10"),
    (b"1" * (MAX_BYTES + 1), "2 MiB"), (b"\xff\xff", "UTF-8"),
    (b"ecg,peak\n3,x\n", "0 or 1"), (b"ecg,peak\n1,0\n", "at least one"),
])
def test_corrupt_inputs_are_rejected(raw, pattern):
    with pytest.raises(ValueError, match=pattern):
        parse_csv(raw, 360 if raw.startswith(b"ecg,peak") else None)


def test_record_timing_is_based_on_source_markers():
    rate = 250
    samples = np.sin(2 * np.pi * np.arange(1100) / rate)
    centers = {2, 250, 500, 750}
    body = "ecg,peak\n" + "\n".join(f"{x},{int(i in centers)}" for i, x in enumerate(samples))
    batch = parse_csv(body.encode(), rate)
    assert batch.positions.tolist() == [250, 500, 750]
    assert batch.omitted == 1
    assert batch.windows.shape == (3, WINDOW)
    assert timing(batch)["rr_ms"] == [992.0, 1000.0, 1000.0]
    assert timing(batch)["median_bpm"] == 60
    assert timing(batch)["marked_peaks"] == 4
    assert timing(batch)["input_rate"] == 250


def test_timing_not_inferred_from_one_beat():
    x = "\n".join(str(np.sin(i)) for i in range(25))
    with pytest.raises(ValueError, match="annotated recordings"):
        parse_csv(x.encode(), 360)
