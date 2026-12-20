import numpy as np
import pytest

from research.context_clips import clips


def test_clips_reset_per_record_and_skip_short_groups():
    centers = np.array([100, 450, 800, 11000, 11300])
    data = {"record": np.repeat(["A", "B"], len(centers)),
            "center": np.tile(centers, 2), "subject": np.repeat(["1", "2"], 5)}
    short = clips(data, 360)
    assert short["record"].tolist() == ["A-0"] * 3 + ["B-0"] * 3
    assert short["subject"].tolist() == ["1"] * 3 + ["2"] * 3
    assert short["center"].tolist() == [100, 450, 800] * 2
    with pytest.raises(ValueError):
        clips(data, 360, seconds=300)
