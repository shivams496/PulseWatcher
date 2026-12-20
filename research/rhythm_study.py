"""Compare offline beat classifiers at validation-only thresholds. No service changes."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from research.context import features, train
from research.context_study import FRESH, INCART_RATE, disjoint, fingerprints
from research.dataset import BEAT_GROUPS, prepare_split
from research.rhythm import fit, limited_cutoff, transform
from research.study import load, save, targets
from research.svdb import RATE as SV_RATE
from pulsewatcher.signal import RATE

ROOT = Path("research-data")
BASE = "context"
CANDIDATES = ("timing", "expanded")
VALIDATION = ("validation", "sv_validation")
TEST = ("test", "external", "fresh", "sv_test")
RATES = {"validation": RATE, "test": RATE, "external": INCART_RATE, "fresh": INCART_RATE,
         "sv_validation": SV_RATE, "sv_test": SV_RATE}


def counts(y, flags):
    return [int(i) for i in confusion_matrix(y, flags, labels=[False, True]).ravel()]


def report(data, flags, previous):
    y = targets(data)
    tn, fp, fn, tp = counts(y, flags)
    groups = np.array([BEAT_GROUPS[s] for s in data["symbol"]])
    classes = {g: [int(flags[groups == g].sum()), int((groups == g).sum())]
               for g in ("N", "S", "V", "F")}
    return {"matrix": [[tn, fp], [fn, tp]], "groups": classes,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "recovered": int((y & flags & ~previous).sum()),
            "new_misses": int((y & ~flags & previous).sum()),
            "removed_false_alarms": int((~y & ~flags & previous).sum()),
            "new_false_alarms": int((~y & flags & ~previous).sum())}


def scores(data, rate, models):
    x = transform(data, rate)
    return {name: model.predict_proba(features(data, rate) if name == BASE else x)[:, 1]
            for name, model in models.items()}


def calibrate(validation, baseline):
    """Limit each candidate to half the prior false alarms on BOTH validation sets."""
    thresholds = {BASE: baseline}
    for key in CANDIDATES:
        limits = []
        for data, predictions in validation.values():
            y = targets(data)
            false_alarms = int(((predictions[BASE] > baseline) & ~y).sum())
            limits.append(limited_cutoff(predictions[key], y, false_alarms // 2))
        thresholds[key] = max(limits)
    # Pick the highest mean recall across validation cohorts, each weighted equally.
    recall = {}
    for key in CANDIDATES:
        recall[key] = float(np.mean([
            np.mean(predictions[key][targets(data)] > thresholds[key])
            for data, predictions in validation.values()]))
    return thresholds, max(CANDIDATES, key=recall.get)


def evaluate(name, data, predictions, cutoffs, rows):
    y = targets(data)
    prior = predictions[BASE] > cutoffs[BASE]
    result = {}
    for key, threshold in cutoffs.items():
        flags = predictions[key] > threshold
        result[key] = report(data, flags, prior)
        for rec in np.unique(data["record"]):
            idx = data["record"] == rec
            rows.append([name, rec, key, *counts(y[idx], flags[idx])])
    print(name, {k: v["matrix"] for k, v in result.items()}, flush=True)
    return result


def verify_holdout(training, extra, validation, data):
    disjoint(training, validation["validation"][0], data["test"])
    disjoint(data["external"], data["fresh"])
    sv = [extra, validation["sv_validation"][0], data["sv_test"]]
    seen = set()
    for part in sv:
        ids = set(part["record"])
        if seen & ids:
            raise ValueError("Overlapping SVDB recordings.")
        seen.update(ids)
    if len(seen) != 78:
        raise ValueError("Incomplete SVDB split.")
    dev = [training, extra] + [v[0] for v in validation.values()]
    windows = set().union(*(fingerprints(part) for part in dev))
    for key, part in data.items():
        if fingerprints(part) & windows:
            raise ValueError(f"Exact development window overlap in {key}.")


def run(training, extra, models, validation, holdouts):
    released = json.loads(Path("docs/context-results.json").read_text())
    cutoffs, primary = calibrate(validation, released["validation"][BASE]["threshold"])
    lock = {"cutoffs": cutoffs, "primary": primary}
    save(ROOT / "rhythm-selection.json", lock)
    print("Locked", lock, flush=True)
    rows, results = [], {}
    for key, (data, predictions) in validation.items():
        results[key] = evaluate(key, data, predictions, cutoffs, rows)
    data = holdouts()
    verify_holdout(training, extra, validation, data)
    for key in TEST:
        results[key] = evaluate(key, data[key], scores(data[key], RATES[key], models), cutoffs, rows)
    for key, prior in (("validation", "validation"), ("test", "test"),
                       ("external", "external"), ("fresh", "additional")):
        if results[key][BASE]["matrix"] != released[prior][BASE]["matrix"]:
            raise ValueError(f"Prior results did not reproduce for {key}.")
    save(ROOT / "rhythm-results.json", {**lock, "results": results})
    with (ROOT / "rhythm-counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cohort", "record", "model", "TN", "FP", "FN", "TP"])
        writer.writerows(rows)


def main():
    prepared = ROOT / "prepared"
    training, extra = [load(prepared, name) for name in ("train", "sv_train")]
    blocks = [(training, RATE)]
    models = {BASE: train(training, RATE), "timing": fit(blocks),
              "expanded": fit(blocks + [(extra, SV_RATE)])}
    models[BASE].n_jobs = 1
    validation = {}
    for key in VALIDATION:
        data = load(prepared, key)
        validation[key] = data, scores(data, RATES[key], models)

    def holdouts():
        fresh, _ = prepare_split(ROOT / "fresh", FRESH, external=True)
        return {key: fresh if key == "fresh" else load(prepared, key) for key in TEST}

    run(training, extra, models, validation, holdouts)


if __name__ == "__main__":
    main()
