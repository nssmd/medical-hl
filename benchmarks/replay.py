"""Replay R23 from the original zip files. All classifier fits require CUDA.

Only training tensors enter fit(). Test labels are used by the evaluator
after predictions. No per-record results are written to disk.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results"
SOURCES = json.loads((HERE / "archives.json").read_text())
SHA = {**SOURCES["univariate"], **SOURCES["multivariate"]}
ECG = json.loads((HERE / "ecg.json").read_text())["data"]
ECG_NAMES = [n[:-4] for n in ECG if n != "splits.zip"]


def rows(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


NAMES = [row["Dataset"] for row in rows("archive-sizes")]


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected archive version: {path.name}")
    return zipfile.ZipFile(path)


def train_test(base, name):
    def read(z, mode):
        stem = name + "_" + mode
        if name in SOURCES["univariate"]:
            with z.open(stem + ".txt") as src:
                a = np.loadtxt(src, dtype=np.float32)
            return a[:, None, 1:].copy(), a[:, 0].astype(np.int64)
        signals, labels = [], []
        with z.open(next(x for x in z.namelist() if x.endswith(stem + ".ts"))) as src:
            for line in src:
                if line.strip().lower() == b"@data":
                    break
            for line in src:
                if line.strip() and not line.startswith(b"#"):
                    channels, label = line.strip().rsplit(b":", 1)
                    signals.append(
                        [
                            np.fromstring(c, sep=",", dtype=np.float32)
                            for c in channels.split(b":")
                        ]
                    )
                    labels.append(label)
        return np.array(signals), np.array(labels)

    with checked(base / (name + ".zip"), SHA[name]) as z:
        train, y = read(z, "TRAIN")
        test, labels = read(z, "TEST")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError(f"Non-finite entries in {name}")
    return np.concatenate([train, test]), np.concatenate([y, labels]), len(y)


def indices(z, name, j, n, size):
    if z is None:
        return np.arange(n), np.arange(n, size)
    key = f"JavaResampleIndices/{name}/resample{j}Indices_"
    train, test = [
        np.loadtxt(z.open(key + k + ".txt"), dtype=np.int64) for k in ["TRAIN", "TEST"]
    ]
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(size))
    if len(train) != n:
        raise ValueError("Unexpected training size")
    if j == 0:
        np.testing.assert_array_equal(np.sort(test), np.arange(n, size))
    return train, test


def infer(x, y, q, train_permutation):
    import torch
    import hl23

    if not torch.cuda.is_available():
        raise RuntimeError("R23 requires a CUDA-enabled PyTorch build and GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(8021)
    with torch.no_grad():
        train, labels = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
        # As in the recorded experiment, build inner folds in the source
        # TRAIN order. Shuffle only for the final refit (the same records).
        recipe = None
        if x.shape[1] > 1 and y.max() == 1:
            recipe = hl23.learn(train, labels)
        perm = torch.as_tensor(train_permutation, device=train.device)
        state = hl23.fit(train[perm], labels[perm], recipe=recipe)
        queries = torch.from_numpy(q).cuda()
        gen = torch.Generator(device="cuda").manual_seed(413)
        order = torch.randperm(len(q), device="cuda", generator=gen)
        logits = torch.empty(
            len(q), int(y.max()) + 1, device="cuda", dtype=torch.float64
        )
        for part in order.split(128):
            logits[part] = hl23.predict(queries[part], state).double()
        if not logits.isfinite().all():
            raise ValueError("Non-finite scores")
        for part in (order[:17].flip(0), order[-1:]):
            scores = hl23.predict(queries[part], state).double()
            torch.testing.assert_close(scores, logits[part], rtol=0.002, atol=0.001)
            if not torch.equal(scores.argmax(1), logits[part].argmax(1)):
                raise ValueError("A prediction changed with query batch order")
        return logits.argmax(1).cpu().numpy(), recipe


def evaluate(args, z):
    expected = {
        (r["archive"], int(r["split"])): int(r["correct"]) for r in rows("audit")
    }
    cols = list(next(r for r in rows("All-18") if r["Model"] == "HL").values())[1:]
    accuracy = dict(zip(NAMES, map(float, cols)))
    names = ECG_NAMES if z else NAMES
    folds = ([args.split] if args.split is not None else range(30)) if z else [0]
    if args.archive:
        if not set(args.archive) <= set(names):
            raise ValueError("Archive is not a member of the requested suite")
        names = args.archive
    results = []
    for k, name in enumerate(names):
        jobs = [j for j in folds if ((j if z else k) % args.shards) == args.shard]
        if not jobs:
            continue
        x, y, n = train_test(args.data, name)
        hashes = np.array([hashlib.sha256(s.tobytes()).hexdigest() for s in x])
        for j in jobs:
            a, b = indices(z, name, j, n, len(y))
            if np.intersect1d(hashes[a], hashes[b]).size:
                raise ValueError(f"Train-test duplicate in {name} split {j}")
            rng = np.random.default_rng(719)
            perm, b = rng.permutation(len(a)), rng.permutation(b)
            classes, labels = np.unique(y[a], return_inverse=True)
            pred, recipe = infer(x[a], labels.astype(np.int64), x[b], perm)
            if recipe is not None:
                weights = {r["model"]: float(r[name]) for r in rows("Weights")}
                error = max(
                    abs(recipe["weights"].get(k, 0.0) - v) for k, v in weights.items()
                )
                print(name, "max absolute training weight deviation", error, flush=True)
            correct = int(np.count_nonzero(classes[pred] == y[b]))
            goal = expected[name, j] if z else round(accuracy[name] * len(b) / 100)
            result = dict(
                archive=name, split=j, correct=correct, total=len(b), expected=goal
            )
            print(json.dumps(result), flush=True)
            results.append(result)
    if not results:
        raise ValueError("No splits for this shard")
    mean = np.mean([r["correct"] / r["total"] for r in results])
    print(f"Completed {len(results)} fits, mean accuracy {100 * mean:.6f}%")
    if any(r["expected"] != r["correct"] for r in results):
        raise RuntimeError(
            "Count mismatch. Inspect the output and numerical environment."
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--suite", choices=["original", "ecg"], default="original")
    p.add_argument("--archive", choices=NAMES, nargs="+")
    p.add_argument("--split", type=int, choices=range(30))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards or (a.split is not None and a.suite != "ecg"):
        p.error("Invalid shard or split. Use --split with --suite ecg.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if a.suite == "ecg":
        with checked(a.data / "splits.zip", ECG["splits.zip"]) as z:
            evaluate(a, z)
    else:
        evaluate(a, None)


if __name__ == "__main__":
    main()
