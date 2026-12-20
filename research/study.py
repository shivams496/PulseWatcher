"""Fit on normal training beats, lock from validation, then score holdouts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import scipy
from sklearn import __version__ as sklearn_version
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits
import torch

from pulsewatcher.models import MODEL_NAMES as MODELS, network, reconstructor
from pulsewatcher.signal import WINDOW, normalize
from research.dataset import BEAT_GROUPS

SEEDS = (17, 43, 71)
EPOCHS = 6
PATCH_EPOCHS = 16
TRAIN_LIMIT = 8192
BATCH = 128
PERCENTILE = 95
SWEEP = (80, 85, 90, 92, 94, 95, 96, 97, 98, 99, 100)


def load(directory, name):
    with np.load(directory / f"{name}.npz", allow_pickle=False) as data:
        return dict(data)


def targets(data):
    return np.array([BEAT_GROUPS[symbol] != "N" for symbol in data["symbol"]])


def errors(reconstruct, x):
    return np.concatenate([((b - reconstruct(b)) ** 2).mean(axis=1)
                           for b in np.array_split(x, max(1, int(np.ceil(len(x) / BATCH))))])


def fit(key, x, seed, path):
    if key == "pca":
        pca = PCA(n_components=8, svd_solver="randomized", random_state=seed).fit(x)
        np.savez(path, mean=pca.mean_, components=pca.components_)
        return []
    torch.manual_seed(seed)
    model = network(key)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003 if key == "patch" else 0.001)
    data = torch.from_numpy(x[:, :, None])
    losses = []
    for epoch in range(PATCH_EPOCHS if key == "patch" else EPOCHS):
        total = 0.0
        for idx in torch.randperm(len(x)).split(BATCH):
            batch = data[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(x))
        print(f"{key} {seed} epoch {epoch + 1} MSE {losses[-1]:.7f}", flush=True)
    torch.save(model.state_dict(), path)
    return losses


def operating_point(y, scores, threshold):
    flagged = scores > threshold
    tn = int((~y & ~flagged).sum())
    fp = int((~y & flagged).sum())
    fn = int((y & ~flagged).sum())
    tp = int((y & flagged).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    return {
        "threshold": float(threshold), "precision": precision, "recall": recall,
        "specificity": tn / max(1, tn + fp),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "fpr": fp / max(1, fp + tn), "fnr": fn / max(1, fn + tp),
        "matrix": [[tn, fp], [fn, tp]],
    }


def metrics(y, scores, threshold):
    return {**operating_point(y, scores, threshold),
            "auc": float(roc_auc_score(y, scores)),
            "ap": float(average_precision_score(y, scores))}


def by_symbol(data, scores, threshold):
    result = []
    for symbol in sorted(set(data["symbol"])):
        pick = data["symbol"] == symbol
        count = int(pick.sum())
        flagged = int((scores[pick] > threshold).sum())
        result.append({"symbol": symbol, "group": BEAT_GROUPS[symbol],
                       "count": count, "flagged": flagged, "rate": flagged / count})
    return result


def curves(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)

    def compact(x, z):
        idx = np.linspace(0, len(x) - 1, min(350, len(x)), dtype=int)
        return np.column_stack((x[idx], z[idx])).round(6).tolist()

    return {"roc": compact(fpr, tpr), "pr": compact(recall, precision)}


def intervals(data, scores, threshold):
    rng = np.random.default_rng(911)
    y = targets(data)
    groups = [np.flatnonzero(data["subject"] == p) for p in np.unique(data["subject"])]
    draws = []
    for _ in range(200):
        indices = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if np.unique(y[indices]).size == 2:
            draws.append(metrics(y[indices], scores[indices], threshold))
    return {k: np.percentile([m[k] for m in draws], [2.5, 97.5]).tolist()
            for k in ("ap", "auc", "f1", "recall", "specificity")}


def perturb(x):
    rng = np.random.default_rng(912)
    t = np.arange(WINDOW) / 360
    return {
        "white_noise_2pct_span": normalize(x + rng.normal(0, .02, x.shape)),
        "mains_50hz_3pct_span": normalize(x + .03 * np.sin(
            2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi, (len(x), 1)))),
    }


def speed(reconstruct, x):
    single, batch = x[:1], x[:BATCH]
    out = {}
    for values, repetitions in ((single, 60), (batch, 12)):
        reconstruct(values)
        elapsed = []
        for _ in range(repetitions):
            start = time.perf_counter_ns()
            reconstruct(values)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
        out[f"batch_{len(values)}_median_ms"] = float(np.median(elapsed))
        out[f"batch_{len(values)}_p95_ms"] = float(np.percentile(elapsed, 95))
    return out


def weight_path(directory, key, seed):
    extension = "npz" if key == "pca" else "pt"
    return directory / f"{key}-{seed}.{extension}"


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fit_candidates(args):
    data = load(args.data, "train")
    val = load(args.data, "validation")
    assert set(data["subject"]).isdisjoint(val["subject"])
    normal = data["x"][data["symbol"] == "N"]
    labels = targets(val)
    for key in args.models:
        trials = []
        for seed in SEEDS:
            x = normal[np.random.default_rng(seed).choice(len(normal), min(TRAIN_LIMIT, len(normal)), replace=False)]
            path = weight_path(args.runs, key, seed)
            losses = fit(key, x, seed, path)
            reconstruct = reconstructor(key, path)
            scores = errors(reconstruct, val["x"])
            normal_scores = scores[~labels]
            threshold = np.percentile(normal_scores, PERCENTILE)
            validation = metrics(labels, scores, threshold)
            sweep = [{"percentile": pct, **operating_point(labels, scores, np.percentile(normal_scores, pct))}
                     for pct in SWEEP]
            trials.append({"seed": seed, "fitted_beats": len(x), "losses": losses,
                           "validation": validation, "sweep": sweep})
            print(f"{key} {seed} validation AP {validation['ap']:.4f}", flush=True)
        save(args.runs / f"{key}.json", trials)


def demo_indices(records, y):
    """Keep the first and last v1 examples per class as anchors and rotate records."""
    indices = []
    for mask in (~y, y):
        eligible = np.flatnonzero(mask)
        anchors = eligible[[0, 99]]
        remaining = eligible[~np.isin(eligible, anchors)]
        queues = [iter(remaining[records[remaining] == name]) for name in np.unique(records[remaining])]
        picks = []
        while len(picks) < 98:
            picks.extend(index for queue in queues if (index := next(queue, None)) is not None)
        indices.extend([anchors[0], *picks[:98], anchors[1]])
    return np.asarray(indices)


def finalize(args):
    trials = {k: json.loads((args.runs / f"{k}.json").read_text()) for k in MODELS}
    # Selection uses only validation AP, before the held-out files are loaded.
    validation_ap = {k: float(np.mean([v["validation"]["ap"] for v in trial]))
                     for k, trial in trials.items()}
    rank = sorted(trials, key=lambda k: -validation_ap[k])
    selected = rank[0] if validation_ap[rank[0]] >= validation_ap["lstm"] + .01 else "lstm"
    deployed_seed = SEEDS[0]  # Fixed independently of validation and test scores.
    save(args.output / "selection.json", {
        "selected": selected, "deployed_seed": deployed_seed, "validation_ap": validation_ap,
        "rule": "Highest mean validation AP if at least 0.01 above LSTM; otherwise retain LSTM.",
        "threshold_percentile": PERCENTILE, "thresholds": {
            k: {trial["seed"]: trial["validation"]["threshold"] for trial in values}
            for k, values in trials.items()
        },
    })
    val = load(args.data, "validation")
    val_normal = val["x"][~targets(val)]
    test = load(args.data, "test")
    external = load(args.data, "external") if args.external else None
    for split in ("train", "validation"):
        assert set(load(args.data, split)["subject"]).isdisjoint(test["subject"])
    y = targets(test)
    artifacts, results, references = {}, {}, {}
    perturbations = perturb(test["x"])
    for key in MODELS:
        for trial in trials[key]:
            seed = trial["seed"]
            path = weight_path(args.runs, key, seed)
            reconstruct = reconstructor(key, path)
            threshold = trial["validation"]["threshold"]
            scores = errors(reconstruct, test["x"])
            trial["test"] = metrics(y, scores, threshold)
            if seed != deployed_seed:
                continue
            destination = args.output / path.name
            destination.write_bytes(path.read_bytes())
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            references[key] = np.sort(errors(reconstruct, val_normal))
            artifacts[key] = {"file": destination.name, "sha256": digest,
                              "threshold": threshold, "seed": seed, "bytes": destination.stat().st_size}
            results[key] = {"name": MODELS[key], "seeds": trials[key], "test": trial["test"],
                            "intervals": intervals(test, scores, threshold),
                            "curves": curves(y, scores), "by_symbol": by_symbol(test, scores, threshold),
                            "perturbations": {label: metrics(y, errors(reconstruct, x), threshold)
                                              for label, x in perturbations.items()},
                            "performance": speed(reconstruct, test["x"])}
            if external is not None:
                ext_scores = errors(reconstruct, external["x"])
                results[key]["external"] = metrics(targets(external), ext_scores, threshold)
            print(f"{key} test AP {trial['test']['ap']:.4f}", flush=True)
    dataset = json.loads((args.data / "dataset.json").read_text())
    save(args.output / "dataset.json", dataset)
    if external is not None:
        save(args.output / "external.json", json.loads((args.data / "external.json").read_text()))
    save(args.output / "study.json", {
        "version": "mitbih-patient-v2", "validation_candidate": selected, "validation_rank": rank,
        "threshold_percentile": PERCENTILE, "seeds": SEEDS, "epochs": EPOCHS,
        "epochs_by_model": {"patch": PATCH_EPOCHS, "lstm": EPOCHS, "cnn": EPOCHS, "pca": 0},
        "test_size": len(y), "test_positive": int(y.sum()),
        "patients": {name: len({r["subject"] for r in split["records"].values()})
                     for name, split in dataset["splits"].items()},
        "external_size": len(external["x"]) if external is not None else None,
        "external_positive": int(targets(external).sum()) if external is not None else None,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "torch": torch.__version__, "sklearn": sklearn_version,
                        "threads": torch.get_num_threads()},
        "artifacts": artifacts, "models": results,
    })
    np.savez_compressed(args.output / "reference.npz", **references)
    sample_indices = demo_indices(test["record"], y)
    np.savez_compressed(args.output / "demo.npz",
                        **{k: test[k][sample_indices] for k in test},
                        positive=y[sample_indices])
    filenames = ["study.json", "dataset.json", "demo.npz", "reference.npz", "selection.json"]
    if external is not None:
        filenames.append("external.json")
    filenames.extend(a["file"] for a in artifacts.values())
    save(args.output / "integrity.json", {
        name: hashlib.sha256((args.output / name).read_bytes()).hexdigest() for name in filenames
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "finalize"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        if args.stage == "fit":
            fit_candidates(args)
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            finalize(args)


if __name__ == "__main__":
    main()
