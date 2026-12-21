"""Retrospective sensitivity analysis after the LTDB false alarm regression."""

import csv
import json
from pathlib import Path

import numpy as np

from pulsewatcher.signal import RATE
from research.context import train
from research.context_study import FRESH
from research.dataset import prepare_split
from research.long_term import IDS, obtain, recording
from research.rhythm import fit
from research.rhythm_blend import KEYS, combine
from research.rhythm_study import BASE, ROOT, RATES, VALIDATION, TEST, counts, report, scores
from research.study import load, save, targets
from research.svdb import RATE as SV_RATE


def limit_flags(records, prior, blend_scores, threshold):
    """Keep the highest-scoring flags within the prior count plus 1% of each block."""
    limited = np.zeros(len(records), dtype=bool)
    for rec in np.unique(records):
        block = np.flatnonzero(records == rec)
        budget = np.count_nonzero(prior[block]) + len(block) // 100
        candidates = block[blend_scores[block] > threshold]
        order = np.argsort(-blend_scores[candidates], kind="stable")
        limited[candidates[order[:budget]]] = True
    return limited


def evaluate(get):
    docs = Path("docs")
    frozen = json.loads((docs / "blend-selection.json").read_text())
    weights = [frozen["weights_in_tenths"][k] for k in KEYS]
    baseline = json.loads((docs / "context-results.json").read_text())["validation"][BASE]
    published = json.loads((docs / "blend-results.json").read_text())["results"]
    long = json.loads((docs / "long-term-results.json").read_text())
    rows, results = [], {}
    pooled = []
    for key in (*VALIDATION, *TEST, *IDS):
        data, predictions = get(key)
        z = combine(predictions, weights)
        prior = predictions[BASE] > baseline["threshold"]
        blend = z > frozen["threshold"]
        limited = limit_flags(data["record"], prior, z, frozen["threshold"])
        flags = {BASE: prior, "blend": blend, "limited": limited}
        expected = long[key] if key in IDS else published[key]
        outcome = {k: report(data, f, prior) for k, f in flags.items()}
        for name in (BASE, "blend"):
            if outcome[name] != expected[name]:
                raise ValueError(f"Original results differ for {key} {name}.")
        results[key] = outcome
        print(key, outcome["limited"]["matrix"], flush=True)
        if key in IDS:
            pooled.append((data["symbol"], prior, blend, limited))
        y = targets(data)
        for rec in np.unique(data["record"]):
            idx = data["record"] == rec
            for name, f in flags.items():
                rows.append([key, rec, name, *counts(y[idx], f[idx])])
    symbols, prior, blend, limited = [np.concatenate(v) for v in zip(*pooled)]
    results["long_term"] = {name: report({"symbol": symbols}, f, prior) for name, f in
                            ((BASE, prior), ("blend", blend), ("limited", limited))}
    save(ROOT / "limit-results.json", results)
    with (ROOT / "limit-counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cohort", "record_or_block", "model", "TN", "FP", "FN", "TP"])
        writer.writerows(rows)


def main():
    prepared = ROOT / "prepared"
    training, extra = [load(prepared, k) for k in ("train", "sv_train")]
    blocks = [(training, RATE)]
    models = {BASE: train(training, RATE), "timing": fit(blocks),
              "expanded": fit(blocks + [(extra, SV_RATE)])}
    models[BASE].n_jobs = 1
    obtain(ROOT / "ltdb")

    def get(k):
        if k in IDS:
            data, rate, _ = recording(ROOT / "ltdb" / k)
        else:
            rate = RATES[k]
            data = (prepare_split(ROOT / "fresh", FRESH, external=True)[0]
                    if k == "fresh" else load(prepared, k))
        return data, scores(data, rate, models)

    evaluate(get)


if __name__ == "__main__":
    main()
