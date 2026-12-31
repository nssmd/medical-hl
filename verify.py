"""Recompute main comparisons from aggregate measurements. No model training."""

import csv, pathlib, math
from statistics import mean

base = pathlib.Path(__file__).parent / "results"


def read(name):
    with (base / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))[1:]


def rank(x, col):
    return 1 + sum((y > x + 1.0e-10) + 0.5 * (abs(x - y) < 1.0e-10) for y in col) - 0.5


data = {r[0]: list(map(float, r[1:])) for r in read("All-18")}
assert len(data) == 12 and all(len(v) == 18 for v in data.values())
for name, year, mu, mr, *_ in read("Mean-18"):
    vals = data[name]
    m = mean(vals)
    avg = mean(rank(x, col) for x, col in zip(vals, zip(*data.values())))
    assert math.isclose(avg, float(mr)) and math.isclose(m, float(mu))
    print(f"{name:24s} mean {m:8.4f}   mean rank {avg:6.3f}")
a, b = data["HL"], data["HIVE-COTE 2.0"]
assert sum(int(r[4]) for r in read("archive-sizes")) == 13580
assert sum(x > y + 1e-9 for x, y in zip(a, b)) == 8
assert sum(abs(x - y) < 1e-9 for x, y in zip(a, b)) == 4
scores = read("public-39")
assert len(scores) == 39
for row in scores:
    assert math.isclose(mean(map(float, row[1:8])), float(row[8]))
    if row[9] and row[10]:
        assert math.isclose((float(row[9]) + 29 * float(row[10])) / 30, float(row[8]))
    if row[0] in ("HL", "HC2", "InceptionT", "ResNet"):
        v = list(map(float, row[1:8]))
        print(row[0], "ECG", mean(v) * 100)
audit = read("audit")
assert len(set((r[0], r[1]) for r in audit)) == len(audit) == 210
assert all(math.isclose(int(r[4]) / int(r[3]), float(r[5])) for r in audit)
assert math.isclose(
    mean(float(r[5]) for r in audit), float(next(r for r in scores if r[0] == "HL")[8])
)
print("DEMO OK")
