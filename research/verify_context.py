"""Refit the context classifier and independently recount the published predictions."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from pulsewatcher.signal import RATE
from research.context import features, train
from research.context_study import FRESH, INCART_RATE, disjoint
from research.dataset import BEAT_GROUPS, prepare_split
from research.study import load


def recount(data, scores, expected):
    """Check both thresholds with scikit-learn and count primary outcomes by record."""
    labels = np.array([BEAT_GROUPS[s] in ("S", "V", "F") for s in data["symbol"]])
    for key in ("context", "sensitive"):
        pred = scores > expected[key]["threshold"]
        cm = confusion_matrix(labels, pred, labels=[False, True])
        if cm.tolist() != expected[key]["matrix"]:
            raise ValueError(f"Count mismatch for {key}: {cm.tolist()}")
    flagged = scores > expected["context"]["threshold"]
    for rec in np.unique(data["record"]):
        rows = data["record"] == rec
        counts = confusion_matrix(labels[rows], flagged[rows], labels=[False, True])
        yield [rec, *counts.ravel()]


def main():
    root = Path("research-data")
    published = json.loads(Path("docs/context-results.json").read_text())
    training, validation, test, external = [
        load(root / "prepared", name) for name in ("train", "validation", "test", "external")]
    disjoint(training, validation, test)
    model = train(training, RATE)
    model.n_jobs = 1
    fresh, _ = prepare_split(root / "fresh", FRESH, external=True)
    disjoint(external, fresh)
    out = root / "context-counts.csv"
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cohort", "public_record", "TN", "FP", "FN", "TP"])
        for key, data, rate in (("validation", validation, RATE), ("test", test, RATE),
                                ("external", external, INCART_RATE),
                                ("additional", fresh, INCART_RATE)):
            scores = model.predict_proba(features(data, rate))[:, 1]
            for row in recount(data, scores, published[key]):
                writer.writerow([key, *row])
    if out.read_text() != Path("docs/context-counts.csv").read_text():
        raise ValueError("Per-record counts differ from the published results.")
    print("Both thresholds and all per-record primary counts match.")


if __name__ == "__main__":
    main()
