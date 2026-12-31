"""Check both editable teasers against the recorded scores."""

from pathlib import Path
from statistics import mean
import csv

root = Path(__file__).resolve().parent


def table(name):
    with (root.parent / "results" / name).open(encoding="utf-8-sig") as f:
        return list(csv.reader(f))


a = next(row for row in table("All-18.csv") if row[0] == "HL")
b = next(row for row in table("public-39.csv") if row[0] == "HL")
for filename in ["teaser.tex", "teaser.svg"]:
    content = (root / filename).read_text()
    for value in [
        f"{mean(map(float, a[1:])):.2f}",
        f"{mean(map(float, b[1:8])) * 100:.3f}",
    ]:
        assert content.count(value) == 1
        print(filename, value)
