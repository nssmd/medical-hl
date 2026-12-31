"""Quantify split reuse without using outcomes or running model selection."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .replay import ECG, ECG_NAMES, NAMES, checked, indices, train_test


def audit(data):
    report = {}
    with checked(data / "splits.zip", ECG["splits.zip"]) as z:
        for name in NAMES:
            x, _, n = train_test(data, name)
            keys = np.array([hashlib.sha256(v.tobytes()).hexdigest() for v in x])
            original = set(range(n, len(x)))
            tests = []
            cross = 0
            folds = range(30) if name in ECG_NAMES else [0]
            for j in folds:
                a, b = indices(z if name in ECG_NAMES else None, name, j, n, len(x))
                cross += int(np.isin(keys[b], keys[a]).sum())
                tests.append(set(map(int, b)))
            rec = {
                "original_test_count": len(original),
                "splits": len(tests),
                "identical_train_test_assignments": cross,
            }
            if len(tests) > 1:
                other = tests[1:]
                rec.update(
                    unique_records=len(set.union(*tests)),
                    test_assignments=sum(map(len, tests)),
                    unique_original_test_reused=len(original & set.union(*other)),
                    mean_original_test_retained_pct=round(
                        100
                        * np.mean(
                            [len(original & test) / len(original) for test in other]
                        ),
                        3,
                    ),
                )
            report[name] = rec
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    print(json.dumps(audit(p.parse_args().data), indent=2))
