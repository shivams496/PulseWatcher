"""Checksummed SVDB 1.0.0 preparation for a fixed record-level split."""

from pathlib import Path
from urllib.request import urlopen

import numpy as np
import wfdb

from pulsewatcher.signal import extract, resample_record
from research.dataset import BEAT_GROUPS, fetch, sha256

SOURCE = "https://physionet.org/files/svdb/1.0.0/"
MANIFEST = "59791a754f68ac6889424a22aced4bffc90b6d03389f9f49ae95b6e345be3552"
RECORDS = "a7aaa1007397792d56c35cb09409dec6e04a84ad09d1ce59fecaa0ff478b6d3f"
RATE = 128
PARTS = {"train": slice(0, 40), "validation": slice(40, 52), "test": slice(52, 78)}


def records(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, digest in (("SHA256SUMS.txt", MANIFEST), ("RECORDS", RECORDS)):
        path = root / name
        if not path.exists():
            with urlopen(SOURCE + name, timeout=60) as response:
                path.write_bytes(response.read())
        if sha256(path) != digest:
            raise ValueError(f"Unexpected SVDB {name}.")
    ids = (root / "RECORDS").read_text().split()
    if len(ids) != 78 or len(set(ids)) != len(ids):
        raise ValueError("Expected 78 distinct SVDB recordings.")
    return {part: ids[selection] for part, selection in PARTS.items()}


def prepare(root, ids):
    fetch("svdb", root, ids)
    rows = {key: [] for key in ("x", "center", "symbol", "record")}
    for rec in ids:
        path = str(root / rec)
        header = wfdb.rdheader(path)
        if header.fs != RATE or header.n_sig != 2:
            raise ValueError(f"Unexpected SVDB channel count or sample rate in {rec}.")
        signal = wfdb.rdrecord(path, channels=[0]).p_signal[:, 0]
        ann = wfdb.rdann(path, "atr")
        accepted = np.isin(ann.symbol, list(BEAT_GROUPS))
        centers = ann.sample[accepted]
        values, indices = resample_record(signal, centers, RATE)
        beats, valid = extract(values, indices)
        rows["x"].append(beats)
        rows["center"].append(centers[valid])
        rows["symbol"].append(np.asarray(ann.symbol)[accepted][valid])
        rows["record"].append(np.repeat(rec, len(beats)))
    # Record identifiers are not verified patient identifiers.
    return {k: np.concatenate(v) for k, v in rows.items()}


def main():
    root = Path("research-data/svdb")
    for part, ids in records(root).items():
        data = prepare(root, ids)
        np.savez_compressed(root.parent / "prepared" / f"sv_{part}.npz", **data)
        print(part, len(ids), "records", len(data["x"]), "beats", flush=True)


if __name__ == "__main__":
    main()
