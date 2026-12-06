"""Versioned PhysioNet acquisition, metadata, and patient-disjoint preparation."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import wfdb

from pulsewatcher.signal import RATE, extract, resample_record

SPLITS = {
    "train": "108 109 112 115 116 118 122 124 203 205 207 208 215 220 223 230".split(),
    "validation": "101 106 114 119 201 202 209".split(),
    "test": "100 103 105 111 113 117 121 123 200 210 212 213 214 219 221 222 228 231 232 233 234".split(),
}
EXCLUDED = {"102", "104", "107", "217"}  # Standard paced-record exclusions.
# MIT-BIH beat annotations in the protocol. Exclude rhythm markers, artifacts,
# unclassifiable Q/? and paced beats. BBB beats remain distinct from literal N.
BEAT_GROUPS = {
    **dict.fromkeys("N L R B e j n".split(), "N"),
    **dict.fromkeys("A a J S".split(), "S"),
    **dict.fromkeys("V E r".split(), "V"),
    "F": "F",
}
# Consecutive public INCART records 01-17 (subjects 1-8), selected before model evaluation.
EXTERNAL = [f"I{i:02d}" for i in range(1, 18)]


def subject(record: str) -> str:
    return "201-202" if record in {"201", "202"} else record


def check_partition() -> None:
    records = [r for split in SPLITS.values() for r in split]
    if len(set(records)) != len(records) or set(records) & EXCLUDED or len(records) != 44:
        raise ValueError("Invalid MIT-BIH record partition.")
    seen = {}
    for split, members in SPLITS.items():
        for record in members:
            other = seen.setdefault(subject(record), split)
            if other != split:
                raise ValueError(f"Subject {subject(record)} crosses partitions.")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(dataset: str, directory: Path, records: list[str]) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    url = f"https://physionet.org/files/{dataset}/1.0.0/"
    hashes_file = directory / "SHA256SUMS.txt"
    if not hashes_file.exists():
        with urlopen(url + hashes_file.name, timeout=60) as response:
            hashes_file.write_bytes(response.read())
    hashes = {name: digest for digest, name in
              (line.split() for line in hashes_file.read_text().splitlines() if line.strip())}
    filenames = [f"{r}.{ext}" for r in records for ext in ("hea", "dat", "atr")]

    def acquire(name: str):
        path = directory / name
        if not path.exists() or sha256(path) != hashes[name]:
            with urlopen(url + name, timeout=90) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != hashes[name]:
                raise ValueError(f"Checksum mismatch for {name}.")
            path.write_bytes(raw)
        return name, hashes[name]

    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(acquire, filenames))


def prepare_split(directory: Path, records: list[str], external: bool = False):
    result = {key: [] for key in ("x", "symbol", "record", "subject", "center")}
    excluded = Counter()
    record_details = {}
    for record in records:
        path = str(directory / record)
        header = wfdb.rdheader(path)
        lead = "II" if external else "MLII"
        rate = int(header.fs)
        if lead not in header.sig_name or rate != (257 if external else RATE):
            raise ValueError(f"{record} does not have expected {lead} lead and sample rate.")
        signal = wfdb.rdrecord(path, channels=[header.sig_name.index(lead)]).p_signal[:, 0]
        ann = wfdb.rdann(path, "atr")
        patient = subject(record)
        if external:
            matches = [line.lower().split("patient ")[1].split()[0]
                       for line in header.comments if line.lower().startswith("patient ")]
            if len(matches) != 1:
                raise ValueError(f"Missing INCART subject for {record}.")
            patient = matches[0]
        accepted = np.isin(ann.symbol, list(BEAT_GROUPS))
        excluded.update(np.asarray(ann.symbol)[~accepted])
        symbols = np.asarray(ann.symbol)[accepted]
        source_centers = ann.sample[accepted]
        signal, centers = resample_record(signal, source_centers, rate)
        beats, valid = extract(signal, centers)
        excluded.update({"invalid_window": int((~valid).sum())})
        result["x"].append(beats)
        result["symbol"].append(symbols[valid])
        result["record"].append(np.repeat(record, len(beats)))
        result["subject"].append(np.repeat(patient, len(beats)))
        result["center"].append(source_centers[valid])
        record_details[record] = {"subject": patient, "rate": rate, "lead": lead,
                                  "count": len(beats)}
    arrays = {key: np.concatenate(value) for key, value in result.items()}
    return arrays, {"records": record_details, "excluded": dict(excluded)}


def drop_cross_split_duplicates(splits: dict) -> dict:
    """Remove exact duplicates from every implicated partition symmetrically."""
    owners = {}
    shared = set()
    keys_by_split = {}
    for split, arrays in splits.items():
        keys = [hashlib.blake2b(row.tobytes(), digest_size=16).digest() for row in arrays["x"]]
        keys_by_split[split] = keys
        for key in keys:
            owner = owners.setdefault(key, split)
            if owner != split:
                shared.add(key)
    removed = {}
    for split, arrays in splits.items():
        mask = np.array([key not in shared for key in keys_by_split[split]], dtype=bool)
        removed[split] = int((~mask).sum())
        splits[split] = {key: value[mask] for key, value in arrays.items()}
    return removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.external:
        hashes = fetch("incartdb", args.raw, EXTERNAL)
        arrays, details = prepare_split(args.raw, EXTERNAL, external=True)
        np.savez_compressed(args.output / "external.npz", **arrays)
        (args.output / "external.json").write_text(json.dumps(
            {"source": "incartdb/1.0.0", "hashes": hashes, **details}, indent=2) + "\n")
        return
    check_partition()
    hashes = fetch("mitdb", args.raw, [r for s in SPLITS.values() for r in s])
    splits, details = {}, {}
    for split, records in SPLITS.items():
        splits[split], details[split] = prepare_split(args.raw, records)
    removed = drop_cross_split_duplicates(splits)
    for split, arrays in splits.items():
        np.savez_compressed(args.output / f"{split}.npz", **arrays)
        details[split].update(symbols=dict(Counter(arrays["symbol"])),
                              beats=len(arrays["x"]), exact_duplicates_removed=removed[split])
    (args.output / "dataset.json").write_text(json.dumps(
        {"source": "mitdb/1.0.0", "hashes": hashes, "splits": details,
         "excluded_records": sorted(EXCLUDED)}, indent=2) + "\n")
    print(json.dumps({s: {"beats": d["beats"], "symbols": d["symbols"],
                          "duplicates_removed": removed[s]} for s, d in details.items()}, indent=2))


if __name__ == "__main__":
    main()
