"""Evaluate offline beat context separately from the single-beat service."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from pulsewatcher.models import reconstructor
from pulsewatcher.signal import RATE
from research.context import cutoff, features, train
from research.dataset import check_partition, fetch, prepare_split, sha256
from research.study import errors, load, metrics, save, targets, weight_path, BEAT_GROUPS

FRESH = [f"I{i:02d}" for i in range(18, 76)]
INCART_RATE = 257
ARTIFACTS = Path("artifacts")
MANIFEST = "73464e360b982c521c144c67dff4899a09a5caf2110c6d98be6115c0d79120e7"


def disjoint(*datasets):
    """Check subject separation within a database (including all repeated records)."""
    seen = set()
    for data in datasets:
        subjects = set(data["subject"])
        if seen & subjects:
            raise ValueError("Subject overlap between cohorts.")
        seen.update(subjects)


def fingerprints(data):
    return {hashlib.sha256(x.tobytes()).digest() for x in data["x"]}


def summarize(data, scores, threshold):
    y = targets(data)
    result = metrics(y, scores, threshold)
    flagged = scores > threshold
    groups = np.array([BEAT_GROUPS[s] for s in data["symbol"]])
    result["groups"] = {
        g: [int(flagged[groups == g].sum()), int((groups == g).sum())]
        for g in ("N", "S", "V", "F")
    }
    # Resample whole patients. Aggregate counts within each draw, so a
    # patient with several records is never split into independent units.
    counts = []
    for patient in np.unique(data["subject"]):
        mask = data["subject"] == patient
        counts.append(np.bincount(2 * y[mask] + flagged[mask], minlength=4))
    counts = np.asarray(counts)
    indices = np.random.default_rng(17).integers(len(counts), size=(2000, len(counts)))
    tn, fp, fn, tp = counts[indices].sum(axis=1).T
    result["patient_bootstrap_95"] = {}
    for key, num, den in (("precision", tp, tp + fp), ("recall", tp, tp + fn),
                          ("fpr", fp, fp + tn)):
        ok = den > 0
        result["patient_bootstrap_95"][key] = (
            np.percentile(num[ok] / den[ok], [2.5, 97.5]).tolist() if ok.any() else None)
    return result


def describe(data):
    return {"beats": len(data["x"]), "subjects": len(np.unique(data["subject"])),
            "records": len(np.unique(data["record"]))}


def fit_models(training, validation):
    disjoint(training, validation)
    models = {}
    results = describe(validation)
    for key, timing in (("context", True), ("shape", False)):
        model = train(training, RATE, timing)
        model.n_jobs = 1  # deterministic order of floating-point vote accumulation
        scores = model.predict_proba(features(validation, RATE, timing))[:, 1]
        threshold = cutoff(targets(validation), scores)
        results[key] = summarize(validation, scores, threshold)
        models[key] = model, timing, threshold
        if timing:
            sensitive = cutoff(targets(validation), scores, minimum_recall=0.90)
            results["sensitive"] = summarize(validation, scores, sensitive)
            models["sensitive"] = model, timing, sensitive
    return models, results


def evaluate(models, data, rate):
    results = describe(data)
    for key, (model, timing, threshold) in models.items():
        scores = model.predict_proba(features(data, rate, timing))[:, 1]
        results[key] = summarize(data, scores, threshold)
    return results


def baseline_scores(data):
    integrity = json.loads((ARTIFACTS / "integrity.json").read_text())
    for key in ("lstm", "patch", "pca"):
        path = weight_path(ARTIFACTS, key, 17)
        if sha256(path) != integrity[path.name]:
            raise ValueError(f"Unexpected weights for {key}")
        yield key, errors(reconstructor(key, path), data["x"])


def benchmark(prepared, fresh, baselines=baseline_scores):
    check_partition()
    training, validation = [load(prepared, name) for name in ("train", "validation")]
    models, validation_results = fit_models(training, validation)
    results = {"validation": validation_results}
    test, external = [load(prepared, name) for name in ("test", "external")]
    disjoint(training, validation, test)
    disjoint(external, fresh)
    if set(fresh["record"]) != set(FRESH):
        raise ValueError("Expected all 58 additional INCART records.")
    new = fingerprints(fresh)
    for previous in (training, validation, test, external):
        if new.intersection(fingerprints(previous)):
            raise ValueError("Exact window overlap with additional INCART cohort.")
    study = json.loads((ARTIFACTS / "study.json").read_text())
    for split, data, rate in (("test", test, RATE), ("external", external, INCART_RATE),
                              ("additional", fresh, INCART_RATE)):
        results[split] = evaluate(models, data, rate)
        print(split, results[split]["context"]["matrix"], flush=True)
        if split != "additional":
            for key in ("lstm", "patch", "pca"):
                results[split][key] = study["models"][key][split]
    for key, scores in baselines(fresh):
        threshold = study["models"][key]["test"]["threshold"]
        results["additional"][key] = summarize(fresh, scores, threshold)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("research-data/prepared"))
    parser.add_argument("--raw", type=Path, default=Path("research-data/fresh"))
    parser.add_argument("--output", type=Path, default=Path("research-data/context.json"))
    args = parser.parse_args()
    fetch("incartdb", args.raw, FRESH)
    if sha256(args.raw / "SHA256SUMS.txt") != MANIFEST:
        raise ValueError("Unexpected INCART 1.0.0 checksum manifest.")
    fresh, _ = prepare_split(args.raw, FRESH, external=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        save(args.output, benchmark(args.prepared, fresh))


if __name__ == "__main__":
    main()
