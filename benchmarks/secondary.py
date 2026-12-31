"""Recompute descriptive intervals from aggregate counts and archive-level scores."""

from pathlib import Path
import csv, json, itertools
import numpy as np

data = Path(__file__).resolve().parents[1] / "results"


def load(filename):
    with (data / filename).open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))[1:]


def interval(z):
    return np.quantile(z, [0.025, 0.975])


def summary(label, delta):
    ix = np.array(list(itertools.product(range(5), repeat=5)))
    lo, hi = interval(delta[ix].mean(axis=1))
    print(f"{label}: {delta.mean():+.4f} pp [{lo:+.4f}, {hi:+.4f}]")
    return [delta.mean(), lo, hi]


models = {r[0]: np.array(r[2:], dtype=float) for r in load("Binary-5.csv")}
ref = json.loads((data / "paired23.json").read_text())
for label in ["R20", "R21"]:
    result = summary("R23 vs " + label, models["R23"] - models[label])
    np.testing.assert_allclose(
        result, [ref[label]["mean_pp"], *ref[label]["interval"]], atol=1.0e-10
    )

raw = load("training-diagnostic.csv")
a, b, c, d = np.array([r[1:] for r in raw], dtype=float).T
print(
    "Selection diagnostics only. These training margins were used to learn the weights."
)
for label, other in [
    ("same four, equal", b),
    ("best single", c),
    ("all twelve, equal", d),
]:
    summary("R23 vs " + label, a - other)

pairs = json.loads((data / "paired24.json").read_text())
rng = np.random.default_rng(413)
for label in ["coverage", "noncase_any"]:
    record = pairs[label]
    n = record["n"]
    counts = np.array(record["paired_counts_minus_zero_plus"])
    assert counts.sum() == n and counts[2] - counts[0] == record["HL"] - record["XGB"]
    draws = rng.multinomial(n, counts / n, size=2000)
    values = (draws[:, 2] - draws[:, 0]) / n
    lo, hi = interval(values)
    np.testing.assert_allclose([lo, hi], record["interval"], atol=1.0e-12)
    print(
        f"HL minus XGBoost {label}: {record['gap'] * 100:+.4f} pp [{100 * lo:+.4f}, {100 * hi:+.4f}]"
    )

pn = json.loads((data / "paired22.json").read_text())
print(
    "Pneumonia AUROC and AP gaps had opposite signs in",
    pn["opposite_sign"],
    "of",
    pn["valid"],
    "paired draws. Exact joint resampling requires the original clinical dataset and predictions.",
)
single = load("single-check.csv")
scores = np.array([[float(x) for x in r[2:]] for r in single])
np.testing.assert_allclose(scores[:, 1] * 100 / scores[:, 0], scores[:, 3], atol=1e-10)
np.testing.assert_allclose(scores[:, 2], models["R23"], atol=1e-10)
summary(
    "Original held-out split, R23 minus best single by training CV",
    scores[:, 2] - scores[:, 3],
)
