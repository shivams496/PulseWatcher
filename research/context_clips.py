"""Stress test the fixed context model with only 30 seconds of neighboring beats."""

from pathlib import Path

import numpy as np

from pulsewatcher.inputs import MAX_BEATS, MAX_SAMPLES
from research.context import cutoff, features, train
from pulsewatcher.signal import RATE
from research.context_study import FRESH, INCART_RATE, disjoint, summarize
from research.dataset import prepare_split
from research.study import load, save, targets


def clips(data, rate, seconds=30):
    """Limit context only. Keep the same preprocessed beat windows for comparison."""
    if seconds <= 0 or seconds * rate > MAX_SAMPLES:
        raise ValueError("Unsupported clip duration.")
    key = np.char.add(np.char.add(data["record"], "-"),
                      (data["center"] // (seconds * rate)).astype(str))
    _, ids, counts = np.unique(key, return_inverse=True, return_counts=True)
    use = (counts[ids] >= 3) & (counts[ids] <= MAX_BEATS)
    subset = {k: v[use] for k, v in data.items()}
    subset["record"] = key[use]
    return subset


def compare(model, threshold, data, rate):
    short = clips(data, rate)
    scores = model.predict_proba(features(short, rate))[:, 1]
    return {"clips": len(np.unique(short["record"])), "excluded": len(data["x"]) - len(scores),
            "metrics": summarize(short, scores, threshold)}


def main():
    prepared = Path("research-data/prepared")
    training, validation, test, external = [
        load(prepared, name) for name in ("train", "validation", "test", "external")]
    disjoint(training, validation, test)
    model = train(training, RATE)
    model.n_jobs = 1
    scores = model.predict_proba(features(validation, RATE))[:, 1]
    threshold = cutoff(targets(validation), scores)
    fresh, _ = prepare_split(Path("research-data/fresh"), FRESH, external=True)
    disjoint(external, fresh)
    results = {k: compare(model, threshold, d, rate)
               for k, d, rate in (("test", test, RATE), ("external", external, INCART_RATE),
                                  ("additional", fresh, INCART_RATE))}
    save(Path("research-data/clips.json"), results)


if __name__ == "__main__":
    main()
