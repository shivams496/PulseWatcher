"""Exploratory follow-up. Choose a convex score blend using validation data only."""

import csv
import json

import numpy as np

from pulsewatcher.signal import RATE
from research.context import train
from research.context_study import FRESH
from research.dataset import prepare_split
from research.rhythm import fit, limited_cutoff
from research.rhythm_study import BASE, CANDIDATES, ROOT, RATES, TEST, VALIDATION, counts, evaluate, scores
from research.study import load, save, targets
from research.svdb import RATE as SV_RATE

KEYS = (BASE, *CANDIDATES)


def combine(predictions, weights):
    if len(weights) != len(KEYS) or min(weights) < 0 or sum(weights) != 10:
        raise ValueError("Expected three nonnegative weights in tenths.")
    return sum(predictions[k] * w for k, w in zip(KEYS, weights)) / 10


def select(validation, baseline):
    if set(validation) != set(VALIDATION):
        raise ValueError("Use only the two validation cohorts.")
    rows = []
    for data, pred in validation.values():
        y = targets(data)
        previous_fp = int(((pred[BASE] > baseline) & ~y).sum())
        rows.append((pred, y, previous_fp * 4 // 5))
    best = None
    for a in range(11):
        for b in range(11 - a):
            weights = (a, b, 10 - a - b)
            values = [(combine(p, weights), y, limit) for p, y, limit in rows]
            t = max(limited_cutoff(z, y, cap) for z, y, cap in values)
            recall = float(np.mean([(z[y] > t).mean() for z, y, _ in values]))
            if best is None or recall > best["mean_validation_recall"]:
                best = {"weights_in_tenths": dict(zip(KEYS, weights)), "threshold": t,
                        "mean_validation_recall": recall}
    return best


def compare(get):
    prior = json.loads((ROOT / "rhythm-results.json").read_text())
    baseline = prior["cutoffs"][BASE]
    validation = {k: get(k) for k in VALIDATION}
    lock = select(validation, baseline)
    save(ROOT / "blend-selection.json", lock)
    print("Selection", lock, flush=True)
    results, rows = {}, []
    for k in (*VALIDATION, *TEST):
        data, z = validation[k] if k in validation else get(k)
        for name in KEYS:
            matrix = prior["results"][k][name]["matrix"]
            if counts(targets(data), z[name] > prior["cutoffs"][name]) != sum(matrix, []):
                raise ValueError(f"Earlier counts differ for {k} {name}.")
        combined = combine(z, [lock["weights_in_tenths"][name] for name in KEYS])
        results[k] = evaluate(k, data, {BASE: z[BASE], "blend": combined},
                              {BASE: baseline, "blend": lock["threshold"]}, rows)
    save(ROOT / "blend-results.json", {**lock, "results": results})
    with (ROOT / "blend-counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cohort", "record", "model", "TN", "FP", "FN", "TP"])
        writer.writerows(rows)


def main():
    prepared = ROOT / "prepared"
    training, extra = [load(prepared, k) for k in ("train", "sv_train")]
    blocks = [(training, RATE)]
    models = {BASE: train(training, RATE), "timing": fit(blocks),
              "expanded": fit(blocks + [(extra, SV_RATE)])}
    models[BASE].n_jobs = 1

    def get(k):
        data = (prepare_split(ROOT / "fresh", FRESH, external=True)[0]
                if k == "fresh" else load(prepared, k))
        return data, scores(data, RATES[k], models)

    compare(get)


if __name__ == "__main__":
    main()
