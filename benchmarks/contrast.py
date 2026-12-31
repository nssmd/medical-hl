"""Paired descriptive ECG contrasts. Split means enter at the dataset level."""

import itertools
import json
import numpy as np
from .replay import ECG_NAMES, rows


def compare():
    data = {r["Method"]: r for r in rows("public-39")}
    keys = ["HC2", "Hydra-MR", "InceptionT", "ResNet"]
    delta = 100 * np.array(
        [[float(data["HL"][n]) - float(data[k][n]) for n in ECG_NAMES] for k in keys]
    )
    # Enumerate all 7^7 ordered, equally likely bootstrap resamples of datasets.
    # Process the first two indices analytically, to avoid a large index tensor.
    m = len(ECG_NAMES)
    indices = np.array(list(itertools.product(range(m), repeat=m - 2)))
    tail = delta[:, indices].sum(axis=2)
    draws = (
        np.concatenate(
            [
                tail + delta[:, i, None] + delta[:, j, None]
                for i, j in itertools.product(range(m), repeat=2)
            ],
            axis=1,
        )
        / m
    )
    lo, hi = np.quantile(draws, (0.025, 0.975), axis=1)
    return {
        k: dict(
            hl_minus_baseline_pp=round(delta[i].mean().item(), 5),
            percentile95=[round(lo[i].item(), 5), round(hi[i].item(), 5)],
            wins=int((delta[i] > 1e-8).sum()),
            losses=int((delta[i] < -1e-8).sum()),
            ties=int((abs(delta[i]) <= 1e-8).sum()),
            excluding_split_zero_pp=round(
                100 * (float(data["HL"]["Rest"]) - float(data[k]["Rest"])), 5
            ),
        )
        for i, k in enumerate(keys)
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
