import numpy as np
import pytest

from pulsewatcher.signal import WINDOW
from research.rhythm import limited_cutoff, rhythm_features, transform
from research.rhythm_study import calibrate, report
from research.svdb import PARTS


def test_svdb_reserved_recordings():
    ids = list(range(78))
    parts = [ids[selection] for selection in PARTS.values()]
    assert [len(p) for p in parts] == [40, 12, 26]
    assert sum(parts, []) == ids


def test_timing_ignores_labels_and_other_records():
    x = np.random.default_rng(42).random((20, WINDOW))
    centers = np.repeat([1, 3, 5, 6, 7, 9, 11, 13, 15, 17], 2)
    data = dict(x=x, center=centers * 128, symbol=np.array(["V"] * 20),
                record=np.array(["a", "b"] * 10))
    start = transform(data, 128)
    data["symbol"][:] = "N"
    data["x"][1::2] = 1
    data["center"][1::2] *= 3
    assert np.array_equal(start[::2], transform(data, 128)[::2])
    assert np.array_equal(start[::2], rhythm_features(x[::2], centers[::2] * 360, 360))


def test_limited_cutoff_conservative_ties_and_zero():
    y = np.array([False, False, False, True])
    scores = np.array([0.1, 0.4, 0.4, 0.8])
    for budget in (0, 1, 2):
        assert np.sum(scores[~y] > limited_cutoff(scores, y, budget)) <= budget
    with pytest.raises(ValueError):
        limited_cutoff(scores, y, -1)


def test_calibration_takes_stricter_of_two_budgets():
    d = {"symbol": ["N", "N", "N", "A"]}
    preds = {"context": np.array([.1, .4, .7, .5]), "timing": np.array([.1, .2, .4, .9]),
             "expanded": np.array([.1, .4, .5, .3])}
    other = dict(preds, timing=np.array([.3, .5, .6, .8]))
    thresholds, primary = calibrate({"first": (d, preds), "second": (d, other)}, .35)
    assert thresholds["timing"] == .5
    assert primary == "timing"


def test_net_improvement_does_not_hide_new_errors():
    d = {"symbol": ["A", "V", "F", "N", "N", "N"]}
    prior = np.array([False, True, False, True, True, False])
    result = report(d, ~prior, prior)
    assert result["recovered"] == 2 and result["new_misses"] == 1
    assert result["removed_false_alarms"] == 2 and result["new_false_alarms"] == 1
    assert result["groups"]["S"] == [1, 1]


def test_blend_rejects_nonvalidation_inputs_and_negative_weights():
    from research.rhythm_blend import combine, select

    with pytest.raises(ValueError):
        select({"validation": (), "test": ()}, 0.3)
    with pytest.raises(ValueError):
        combine({}, (-1, 1, 10))


def test_blend_respects_each_validation_limit():
    from research.rhythm_blend import combine, select

    rng = np.random.default_rng(27)
    validation = {key: ({"symbol": ["A", "V", "N", "N", "N"] * 20},
                        {m: rng.random(100) for m in ("context", "timing", "expanded")})
                  for key in ("validation", "sv_validation")}
    result = select(validation, 0.6)
    for data, scores in validation.values():
        ref = np.array(data["symbol"]) == "N"
        blend = combine(scores, list(result["weights_in_tenths"].values()))
        prior = (scores["context"][ref] > 0.6).sum()
        assert (blend[ref] > result["threshold"]).sum() <= prior * 4 // 5


@pytest.mark.parametrize("study", ["rhythm", "blend"])
def test_published_record_counts_reconcile(study):
    import csv
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs"
    results = json.loads((root / f"{study}-results.json").read_text())["results"]
    with (root / f"{study}-counts.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for key, cohort in results.items():
        base = np.array(cohort["context"]["matrix"])
        for model, values in cohort.items():
            match = [r for r in rows if r["cohort"] == key and r["model"] == model]
            assert len(match) == len({r["record"] for r in match}) > 0
            totals = np.array([sum(int(r[k]) for r in match)
                               for k in ("TN", "FP", "FN", "TP")]).reshape(2, 2)
            assert totals.tolist() == values["matrix"]
            assert totals.sum(axis=1).tolist() == base.sum(axis=1).tolist()
            assert totals[0, 1] - base[0, 1] == values["new_false_alarms"] - values["removed_false_alarms"]
            assert totals[1, 0] - base[1, 0] == values["new_misses"] - values["recovered"]


def test_limit_resets_per_block_and_only_uses_strict_flags():
    from research.alert_limit import limit_flags

    ids = np.repeat(np.arange(3), [100, 99, 3])
    prior = np.zeros(len(ids), dtype=bool)
    prior[-2:] = True
    scores = np.zeros(len(ids))
    scores[[3, 4, 100, -3, -2, -1]] = [.8, .8, .99, .3, .4, .2]
    chosen = limit_flags(ids, prior, scores, .3)
    assert np.flatnonzero(chosen).tolist() == [3, 200]


def test_limit_never_adds_candidates_or_exceeds_block_budget():
    from research.alert_limit import limit_flags

    rng = np.random.default_rng(39)
    ids = rng.integers(0, 20, 5000)
    scores = rng.random(len(ids))
    previous = rng.random(len(ids)) > .86
    flags = limit_flags(ids, previous, scores, .6)
    assert np.all(scores[flags] > .6)
    for i in np.unique(ids):
        block = ids == i
        assert flags[block].sum() <= previous[block].sum() + block.sum() // 100


def test_all_limited_counts_match_and_report_block_regressions():
    import csv
    import json
    from pathlib import Path
    from research.long_term import IDS

    root = Path(__file__).resolve().parents[1] / "docs"
    outcomes = json.loads((root / "limit-results.json").read_text())
    with (root / "limit-counts.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for key, models in outcomes.items():
        keys = IDS if key == "long_term" else (key,)
        match = [row for row in rows if row["cohort"] in keys]
        for name, entry in models.items():
            selected = [r for r in match if r["model"] == name]
            assert len(selected) == len({(r["cohort"], r["record_or_block"]) for r in selected}) > 0
            sums = [sum(int(row[k]) for row in selected) for k in ("TN", "FP", "FN", "TP")]
            assert sums == sum(entry["matrix"], [])
            tn, fp, fn, tp = sums
            assert entry["groups"]["N"] == [fp, tn + fp]
            assert entry["recovered"] - entry["new_misses"] == models["context"]["matrix"][1][0] - fn
            assert entry["new_false_alarms"] - entry["removed_false_alarms"] == fp - models["context"]["matrix"][0][1]
