"""Frozen evaluation of every recording in the MIT-BIH Long-Term ECG Database."""

import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import wfdb

from pulsewatcher.signal import RATE, extract, resample_record
from research.context import train
from research.context_study import fingerprints
from research.dataset import BEAT_GROUPS, fetch, sha256
from research.rhythm import fit
from research.rhythm_blend import KEYS, combine
from research.rhythm_study import BASE, ROOT, report, scores
from research.study import load, save
from research.svdb import RATE as SV_RATE

MANIFEST = "c0819a5e588064a6bb7bbaa5b6e2e17e59cdb6c848cfa17b84e8c0f2db5311b1"
IDS = ("14046", "14134", "14149", "14157", "14172", "14184", "15814")


def obtain(root):
    root.mkdir(exist_ok=True, parents=True)
    path = root / "SHA256SUMS.txt"
    if not path.exists():
        with urlopen("https://physionet.org/files/ltdb/1.0.0/SHA256SUMS.txt", timeout=60) as f:
            path.write_bytes(f.read())
    if sha256(path) != MANIFEST:
        raise ValueError("Unexpected LTDB manifest.")
    fetch("ltdb", root, list(IDS))


def recording(path):
    # Read digital ECG1 because these headers specify zero gain. Min-max
    # normalization is invariant to a positive linear calibration.
    raw = wfdb.rdrecord(str(path), channels=[0], physical=False)
    rate = int(raw.fs)
    if rate != 128 or raw.sig_name[0] != "ECG1":
        raise ValueError(f"Unexpected LTDB signal for {path.name}.")
    ann = wfdb.rdann(str(path), "atr")
    accepted = np.isin(ann.symbol, list(BEAT_GROUPS))
    centers = ann.sample[accepted]
    symbols = np.array(ann.symbol)[accepted]
    signal = raw.d_signal[:, 0].astype(float)
    # Each 30 minute block starts on an exact 360 Hz boundary. Keep all full
    # windows, leaving out centers at the boundaries and blocks under 3 beats.
    width = rate * 1800
    rows = []
    for start in range(0, len(signal), width):
        idx = (centers >= start) & (centers < start + width)
        if idx.sum() < 3:
            continue
        values, loc = resample_record(signal[start:start + width], centers[idx] - start, rate)
        x, mask = extract(values, loc)
        if len(x) >= 3:
            rows.append((x, centers[idx][mask], symbols[idx][mask],
                         np.repeat(start // width, len(x))))
    data = dict(zip(("x", "center", "symbol", "record"),
                    [np.concatenate(col) for col in zip(*rows)]))
    return data, rate, len(centers) - len(data["x"])


def evaluate(models):
    root = ROOT / "ltdb"
    obtain(root)
    frozen = json.loads(Path("docs/blend-selection.json").read_text())
    weights = [frozen["weights_in_tenths"][k] for k in KEYS]
    baseline = json.loads(Path("docs/context-results.json").read_text())["validation"][BASE]
    seen = set()
    for key in ("train", "validation", "sv_train", "sv_validation"):
        seen.update(fingerprints(load(ROOT / "prepared", key)))
    results = {}
    all_symbols, old, new = [], [], []
    for rec in IDS:
        data, rate, excluded = recording(root / rec)
        if fingerprints(data) & seen:
            raise ValueError(f"Identical beat in development and {rec}.")
        z = scores(data, rate, models)
        before = z[BASE] > baseline["threshold"]
        after = combine(z, weights) > frozen["threshold"]
        results[rec] = {"excluded_eligible": excluded, BASE: report(data, before, before),
                        "blend": report(data, after, before)}
        print(rec, results[rec][BASE]["matrix"], results[rec]["blend"]["matrix"], flush=True)
        old.append(before)
        new.append(after)
        all_symbols.append(data["symbol"])
    data = {"symbol": np.concatenate(all_symbols)}
    before, after = np.concatenate(old), np.concatenate(new)
    results["pooled"] = {BASE: report(data, before, before), "blend": report(data, after, before)}
    save(ROOT / "long-term-results.json", results)


def main():
    training, extra = [load(ROOT / "prepared", k) for k in ("train", "sv_train")]
    blocks = [(training, RATE)]
    models = {BASE: train(training, RATE), "timing": fit(blocks),
              "expanded": fit(blocks + [(extra, SV_RATE)])}
    models[BASE].n_jobs = 1
    evaluate(models)


if __name__ == "__main__":
    main()
