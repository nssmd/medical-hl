"""CPU checks for indexing, selector construction, window boundaries and reports."""

import json
import unittest
import numpy as np
import torch
from benchmarks.replay import NAMES, SHA, DATA, ECG_NAMES, rows
from benchmarks.contrast import compare
from hl23.model import recipes, split
from icu.sepsis.windows import windows


class Tests(unittest.TestCase):
    def test_grouped_folds(self):
        x = np.repeat(np.arange(20, dtype=np.float32), 2).reshape(40, 1, 1)
        y = np.repeat(np.arange(20) % 2, 2)
        for seed in (413, 827, 1201):
            seen = []
            for tr, va in split(x, y, seed):
                self.assertFalse(set(x[tr].ravel()) & set(x[va].ravel()))
                self.assertEqual(set(y[tr]), {0, 1})
                seen.extend(va)
            self.assertEqual(sorted(seen), list(range(40)))
        y[0] = 1
        with self.assertRaises(ValueError):
            list(split(x, y, 413))

    def test_mix(self):
        w = recipes()
        self.assertEqual(w.shape, (210, 12))
        self.assertEqual(len(np.unique(w, axis=0)), 210)
        np.testing.assert_allclose(w.sum(axis=1), 1.0)
        self.assertEqual(np.count_nonzero((w > 0).sum(axis=1) == 1), 12)

    def test_trailing_window(self):
        x = torch.arange(8).float().reshape(-1, 1)
        age = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        z = windows(x, age, torch.tensor([4, 6]))
        self.assertTrue(torch.isnan(z[0, :47]).all())
        self.assertTrue(torch.isnan(z[1, :45]).all())
        self.assertEqual(z[1, -3:, 0].tolist(), [4.0, 5.0, 6.0])

    def test_split_report(self):
        self.assertEqual(len(NAMES), 18)
        self.assertEqual(set(NAMES), set(SHA))
        d = json.loads((DATA / "overlap.json").read_text())
        self.assertEqual(
            sum(r["identical_train_test_assignments"] for r in d.values()), 0
        )
        self.assertEqual(sum(r["original_test_count"] for r in d.values()), 13580)
        self.assertEqual(
            sum(d[n]["unique_original_test_reused"] for n in ECG_NAMES), 11910
        )
        rec = rows("audit")
        self.assertEqual(
            {(r["archive"], int(r["split"])) for r in rec},
            {(name, i) for name in ECG_NAMES for i in range(30)},
        )
        self.assertEqual(sum(int(r["test"]) for r in rec), 357300)

    def test_contrasts(self):
        self.assertEqual(
            compare(), json.loads((DATA / "ecg-contrasts.json").read_text())
        )


if __name__ == "__main__":
    unittest.main()
