"""Check figure labels and all five rows of the vote comparison."""

import csv
from pathlib import Path
import re
import xml.etree.ElementTree as ET

path = Path(__file__).resolve().parent
source = (path / "teaser.tex").read_text()
poster = (path / "poster.tex").read_text()
assert source.count("{heart.png}") == 1 and "{teaser.pdf}" in poster
for key in ("LLM", "offline", "inference", "neural network", "Freeze code", "Fit offline", "def", "predict", "state", "Revise", "Write code", "Evaluate"):
    assert key.lower() in source.lower(), key
assert "Zimo Wen" in poster and "Yifei Shen" in poster
method = (path / "algorithm.tex").read_text()
assert r"12+66\times3=210" in method
assert r"1/4,\ 1/2,\ 3/4" in method
svg = ET.parse(path / 'teaser.svg')
assert len(svg.findall('.//{*}image')) == 1
with (path / "cases.tex").open() as f:
    rows = [re.findall(r"\{([^{}]+)\}", r) for r in f if r.startswith(r"\CaseRow{")]
assert len(rows) == 5
results = path.parent / "results" / "single-check.csv"
if not results.is_file():
    results = path / "single-check.csv"
with results.open(encoding="utf-8-sig") as f:
    for i, (row, d) in enumerate(zip(rows, csv.DictReader(f), strict=True), 1):
        j, dataset, program, single, vote, gain = row
        assert int(j) == i and dataset == d["archive"]
        assert program.replace(r"\_", "_") == d["best_by_training_cv"]
        a = 100 * int(d["correct_single"]) / int(d["n"])
        b = float(d["R23"])
        for x, y in zip((single, vote, gain), (a, b, b-a)):
            assert abs(float(x)-y) < 1e-7, (dataset, x, y)
print("Checked the teaser, poster and five matched accuracy comparisons.")
