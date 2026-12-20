"""Load the versioned research release and score prepared beat windows."""

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np

from pulsewatcher.inputs import SignalBatch, timing
from pulsewatcher.models import reconstructor
from pulsewatcher.signal import RATE, WINDOW

ModelKey = Literal["lstm", "cnn", "pca", "patch"]
Population = Literal["reference", "other"]
DEFAULT_MODEL: ModelKey = "lstm"


class Engine:
    def __init__(self, root: Path):
        integrity = json.loads((root / "integrity.json").read_text())
        self.study = json.loads(self._verified(root, integrity, "study.json").read_text())
        self.dataset = json.loads(self._verified(root, integrity, "dataset.json").read_text())
        with np.load(self._verified(root, integrity, "demo.npz"), allow_pickle=False) as demo:
            self.demo = dict(demo)
        with np.load(self._verified(root, integrity, "reference.npz"), allow_pickle=False) as reference:
            self.reference = dict(reference)
        self.reconstruct = {}
        self.reference_distribution = {}
        for key in self.study["artifacts"]:
            artifact = self.study["artifacts"][key]
            path = self._verified(root, integrity, artifact["file"])
            if artifact["sha256"] != integrity[path.name]:
                raise ValueError(f"Release manifest mismatch for {key}.")
            if len(self.reference[key]) == 0 or not np.isfinite(self.reference[key]).all():
                raise ValueError(f"Reference scores are invalid for {key}.")
            self.reconstruct[key] = reconstructor(key, path)
            counts, edges = np.histogram(self.reference[key], bins=32)
            self.reference_distribution[key] = {"counts": counts.tolist(), "edges": edges.tolist()}
        self.demo_indices = {
            "reference": np.flatnonzero(~self.demo["positive"]),
            "other": np.flatnonzero(self.demo["positive"]),
        }

    @staticmethod
    def _verified(root, manifest, name):
        if name != Path(name).name:
            raise ValueError("Invalid artifact name.")
        path = root / name
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != manifest.get(name):
            raise ValueError(f"Release checksum mismatch for {name}.")
        return path

    def catalog(self):
        return {
            **self.study,
            "default": DEFAULT_MODEL,
            "reference_distribution": self.reference_distribution,
            "demo": {key: len(rows) for key, rows in self.demo_indices.items()},
            "splits": {name: {"beats": value["beats"], "records": len(value["records"])}
                       for name, value in self.dataset["splits"].items()},
        }

    def example(self, key: ModelKey, group: Population, index: int):
        indices = self.demo_indices[group]
        if not 0 <= index < len(indices):
            raise IndexError("That reference beat is unavailable.")
        row = indices[index]
        record = str(self.demo["record"][row])
        annotation = str(self.demo["symbol"][row])
        batch = SignalBatch(self.demo["x"][[row]], self.demo["center"][[row]],
                            "demo", WINDOW, RATE)
        result = self.analyze(key, batch)
        result["source"].update(record=record, annotation=annotation, example=index + 1,
                                population=group)
        return result

    def analyze(self, key: ModelKey, batch: SignalBatch):
        threshold = self.study["artifacts"][key]["threshold"]
        x = batch.windows
        recon = np.concatenate([self.reconstruct[key](part)
                                for part in np.array_split(x, int(np.ceil(len(x) / 64)))])
        residual = (x - recon) ** 2
        scores = residual.mean(axis=1)
        reference = self.reference[key]
        percentile = np.searchsorted(reference, scores, side="left") * 100 / len(reference)
        beats = [
            {"input": given.tolist(), "reconstruction": fitted.tolist(),
             "residual": per_sample.tolist(), "mse": float(score),
             "percentile": float(pctl), "flagged": bool(score > threshold),
             "position": int(position)}
            for given, fitted, per_sample, score, pctl, position in
            zip(x, recon, residual, scores, percentile, batch.positions, strict=True)
        ]
        return {
            "version": self.study["version"], "model": key, "threshold": threshold,
            "source": {"kind": batch.kind, "samples": batch.input_samples,
                       "omitted": batch.omitted, "rate": batch.rate},
            "timing": timing(batch), "beats": beats,
            "flagged_count": sum(beat["flagged"] for beat in beats),
        }
