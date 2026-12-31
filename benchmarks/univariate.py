"""Common-coverage comparison using published partition 0. Supply local CSV files."""

from pathlib import Path
import argparse
import csv
import numpy as np
from .replay import rows, NAMES


def evaluate(folder):
    names = NAMES[:10]
    results = {}
    for r in rows("All-18"):
        if r["Model"] in ("HL", "HIVE-COTE 2.0", "ROCKET"):
            results[r["Model"]] = np.array(list(r.values())[1:11], float)
    for source, label in [
        ("InceptionT", "InceptionTime"),
        ("ResNet", "ResNet"),
        ("Hydra-MR", "Hydra-MR"),
        ("Multi-R", "MultiRocket"),
    ]:
        with (folder / (source + ".csv")).open(encoding="utf-8-sig") as f:
            raw = csv.reader(f)
            assert next(raw)[1] == "0"
            scores = {row[0]: float(row[1]) for row in raw if row}
        results[label] = np.array([scores[n] for n in names]) * 100
    return {k: round(v.mean().item(), 5) for k, v in results.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    for name, score in evaluate(parser.parse_args().data).items():
        print(name, score)
