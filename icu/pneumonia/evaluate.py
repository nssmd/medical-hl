"""Recreate the eICU Demo pneumonia documentation evaluation from local source CSVs."""

from pathlib import Path
import argparse
import hashlib
import importlib
from itertools import combinations
from fractions import Fraction
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score

F = range(5)


def prepare(R):
    key = "patientunitstayid"

    def table(n, cols):
        return pd.read_csv(R / (n + ".csv.gz"), usecols=[key] + cols, low_memory=False)

    p = table(
        "patient", ["uniquepid", "hospitalid", "age", "unitdischargeoffset"]
    ).set_index(key)
    assert p.index.is_unique and p[["uniquepid", "hospitalid"]].notna().all().all()
    age = pd.to_numeric(
        p.age.str.replace(">", "", regex=False).str.strip(), errors="coerce"
    )
    flow = {"all stays": len(p), "all patients": p.uniquepid.nunique()}
    p = p[(age >= 18) & (p.unitdischargeoffset >= 360)]
    flow["adult 6h"] = len(p)
    dx = table("diagnosis", ["diagnosisoffset", "diagnosisstring"])
    dx = dx[
        dx.diagnosisoffset.between(0, 1440)
        & (dx.diagnosisoffset <= dx[key].map(p.unitdischargeoffset))
        & dx.diagnosisstring.notna()
    ]
    event = (
        dx[
            dx.diagnosisstring.str.lower().str.contains(
                r"(?:^|\|)pneumonia(?:\||$)", regex=True, na=False
            )
        ]
        .groupby(key)
        .diagnosisoffset.min()
    )
    p = p.loc[p.index.isin(dx[key])]
    flow["with diagnosis"] = len(p)
    periodic = [
        "heartrate",
        "respiration",
        "sao2",
        "temperature",
        "systemicsystolic",
        "systemicdiastolic",
        "systemicmean",
    ]
    cuffs = ["noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"]
    tests = [
        "WBC x 1000",
        "platelets x 1000",
        "Hgb",
        "RDW",
        "sodium",
        "potassium",
        "glucose",
        "BUN",
        "creatinine",
        "bicarbonate",
        "anion gap",
        "pH",
        "paCO2",
        "paO2",
        "FiO2",
        "lactate",
        "albumin",
    ]
    channels = periodic + cuffs + tests
    bounds = (
        [(12, 280), (1, 90), (20, 100), (22, 45)]
        + [(25, 300), (10, 220), (15, 260)] * 2
        + [
            (0.01, 500),
            (1, 2500),
            (1, 30),
            (4, 50),
            (70, 210),
            (0.5, 13),
            (5, 2200),
            (0, 350),
            (0.05, 50),
            (1, 70),
            (-10, 80),
            (6.4, 8.2),
            (4, 250),
            (5, 800),
            (18, 100),
            (0, 50),
            (0.1, 9),
        ]
    )
    assert len(bounds) == len(channels) == 27
    x = np.full((len(p), 27, 72), np.nan, dtype="float32")
    info = {}

    def insert(a, k, t, value):
        lo, hi = bounds[channels.index(k)]
        ok = value.between(lo, hi) & a[key].isin(p.index)
        assert t[ok].between(0, 359).all()
        z = value[ok].groupby([a.loc[ok, key], t[ok] // 5]).median()
        i = p.index.get_indexer(z.index.get_level_values(0))
        j = z.index.get_level_values(1).to_numpy(dtype=int)
        assert i.min() >= 0 and j.min() >= 0 and j.max() < 72
        x[i, channels.index(k), j] = z.to_numpy()
        info[k] = dict(n=int(ok.sum()), max_minute=int(t[ok].max()), bounds=[lo, hi])

    for kind, cols, h in [
        ("vitalPeriodic", periodic, 355),
        ("vitalAperiodic", cuffs, 359),
    ]:
        a = table(kind, ["observationoffset"] + cols)
        a = a[a.observationoffset.between(0, h) & a[key].isin(p.index)]
        for k in cols:
            insert(a, k, a.observationoffset, a[k])
    a = table(
        "lab", ["labname", "labresult", "labresultoffset", "labresultrevisedoffset"]
    )
    a = a[
        a.labname.isin(tests)
        & a.labresultoffset.between(0, 359)
        & a.labresultrevisedoffset.between(0, 359)
    ]
    for k in tests:
        q = a[a.labname == k]
        v = q.labresult
        if k == "FiO2":
            v = v.mask((v > 0) & (v <= 1), v * 100)
        insert(q, k, q[["labresultoffset", "labresultrevisedoffset"]].max(axis=1), v)
    eligible = (np.isfinite(x[:, 0]).sum(1) >= 3) & np.isfinite(x[:, 1:3]).any((1, 2))
    rng = np.random.default_rng(20261230)
    q = p.iloc[rng.permutation(np.flatnonzero(eligible))]
    flow["monitor support"] = len(q)
    q = q.drop_duplicates("uniquepid")
    x = x[p.index.get_indexer(q.index)]
    ids = pd.factorize(q.uniquepid)[0]
    sites = pd.factorize(q.hospitalid)[0]
    hashes = [hashlib.sha256(row.tobytes()).digest() for row in x]
    assert len(set(hashes)) == len(ids) == len(set(ids))
    count = np.bincount(sites)
    balance = np.zeros(5, int)
    mapping = np.zeros(len(count), int)
    for j in sorted(rng.permutation(len(count)), key=lambda i: -count[i]):
        k = int(np.argmin(balance))
        mapping[j] = k
        balance[k] += count[j]
    fold = mapping[sites]
    stamp = event.reindex(q.index).fillna(100000).to_numpy()
    y = (stamp <= 1440).astype("int64")
    return dict(x=x, y=y, fold=fold, site=sites, patient=ids, stamp=stamp)


programs = ["icu_astra", "sparse_astra", "icu_opus", "icu_opus2", "trajectory"]


def split(d, i, j):
    assert i in F and (j in F or j == -1) and i != j
    group = d["fold"]
    rng = np.random.default_rng(1670 + 11 * i + j)
    train = np.flatnonzero((group != i) & (group != j))
    valid = np.flatnonzero(group == (j if j >= 0 else i))
    for k in ["site", "patient"]:
        assert not set(d[k][train]) & set(d[k][valid])
    if j >= 0:
        assert not set(d["site"][np.r_[train, valid]]) & set(d["site"][group == i])
    return rng.permutation(train), rng.permutation(valid)


def stage(d, i, j, ablate=False):
    tr, va = split(d, i, j)
    fields = dict(x=d["x"][tr], y=d["y"][tr], q=d["x"][va])
    if ablate:
        fields["x"][:, 10:] = np.nan
        fields["q"][:, 10:] = np.nan
    return fields


@torch.no_grad()
def predict(name, fields):
    model = importlib.import_module("icu.pneumonia." + name)
    torch.manual_seed(8021)
    x, y, q = [torch.from_numpy(fields[key]).cuda() for key in ("x", "y", "q")]
    state = model.fit(x, y)
    order = torch.randperm(
        len(q), device="cuda", generator=torch.Generator(device="cuda").manual_seed(413)
    )
    scores = torch.empty(len(q), dtype=torch.float64, device="cuda")
    for idx in order.split(128):
        scores[idx] = model.predict(q[idx], state).double()
    if not scores.isfinite().all():
        raise ValueError("Non-finite scores")
    return scores.cpu().numpy()


def auc(y, v):
    p = int(y.sum())
    n = len(y) - p
    assert p and n and np.isfinite(v).all()
    r = rankdata(v)
    return Fraction(int(round(2 * r[y == 1].sum())) - p * (p + 1), 2 * n * p)


def candidates():
    tags = sorted(programs)
    for a in tags:
        yield {a: 1.0}
    for a, b in combinations(tags, 2):
        for w in [0.25, 0.5, 0.75]:
            yield {a: w, b: 1 - w}


def learn(d, i):
    other = [j for j in F if j != i]
    labels = {}
    for j in other:
        tr, va = split(d, i, j)
        assert not np.any(d["fold"][va] == i) and not np.any(d["fold"][tr] == i)
        labels[j] = d["y"][va]
    z = {}
    norm = {}
    for t in programs:
        raw = {j: predict(t, stage(d, i, j)) for j in other}
        allv = np.concatenate(list(raw.values()))
        mu, sd = float(allv.mean()), max(1.0e-8, float(allv.std()))
        norm[t] = [mu, sd]
        z[t] = {j: (val - mu) / sd for j, val in raw.items()}
    rows = []
    for w in candidates():
        values = [auc(labels[j], sum(v * z[t][j] for t, v in w.items())) for j in other]
        rows.append(
            dict(
                weights=w,
                mean=str(sum(values) / 4),
                worst=str(min(values)),
                scores=list(map(float, values)),
            )
        )
    rows.sort(
        key=lambda r: (
            -Fraction(r["mean"]),
            -Fraction(r["worst"]),
            len(r["weights"]),
            list(r["weights"].items()),
        )
    )
    assert len(rows) == 35
    return dict(chosen=rows[0], norm=norm, ranking=rows)


def run(folder):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cohort = prepare(folder)
    counts = (
        len(cohort["y"]),
        int(cohort["y"].sum()),
        int((cohort["stamp"] < 360).sum()),
    )
    if counts != (1582, 189, 162):
        raise ValueError("Check the dataset version and input files")
    out = {"primary": [], "no_early_code": []}
    for i in F:
        cfg = learn(cohort, i)
        weights = cfg["chosen"]["weights"]
        nm = cfg["norm"]
        _, query = split(cohort, i, -1)
        fields = stage(cohort, i, -1)
        scores = sum(
            w * (predict(t, fields) - nm[t][0]) / nm[t][1] for t, w in weights.items()
        )
        for task in out:
            mask = (
                cohort["stamp"][query] >= 360
                if task == "no_early_code"
                else np.ones(len(query), bool)
            )
            labels = cohort["y"][query][mask]
            out[task].append(
                (
                    roc_auc_score(labels, scores[mask]),
                    average_precision_score(labels, scores[mask]),
                )
            )
        print("Hospital group", i, "weights", weights, flush=True)
    for task in out:
        auroc, ap = np.mean(out[task], axis=0)
        print(f"{task}  AUROC {auroc:.6f}  AP {ap:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    run(parser.parse_args().data)
