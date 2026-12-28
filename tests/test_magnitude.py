"""Check the model-independent cutoffs and the held-out accounting identities."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src.data import CORE, panel
from src.evaluation import advantage, fitted, read
from src.magnitude import DECILES, SIZES, decile_codes, size_masks
from src.validation import block_indices


class MagnitudeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, x, _ = panel()
        models = fitted({s: returns[:1400] for s, returns in x.items()})
        cls.train = np.stack([abs(x[s][:1400]) for s in CORE])
        cls.test = np.stack([abs(x[s][1400:]) for s in CORE])
        cls.d = np.stack([advantage(x[s][1400:], *models[s][:2]) for s in CORE])
        cls.cuts = np.percentile(cls.train, np.arange(10, 100, 10), axis=1).T
        cls.codes = (cls.test[:, :, None] > cls.cuts[:, None, :]).sum(axis=2)

    def test_training_only_and_ties(self):
        training = np.arange(1400, dtype=float)
        cuts, _ = decile_codes(training, np.array([0.]))
        same, labels = decile_codes(training, np.r_[-cuts, cuts, 1e5])
        assert_array_equal(cuts, same)
        assert_array_equal(labels, np.r_[0:9, 0:9, 9])
        assert_array_equal(np.sum(size_masks(labels), axis=0), np.ones(len(labels)))
        rows = read("supplementary/training_deciles")
        self.assertEqual([r["stock"] for r in rows], list(CORE))
        for j, row in enumerate(rows):
            assert_allclose([float(row[f"p{k}0_pct"]) for k in range(1, 10)], 100*self.cuts[j])
            self.assertEqual(row["small_inside_center"], "True")
            self.assertEqual(row["d9_inside_shoulders"], "True")

    def test_all_bands_and_deciles(self):
        sizes = (self.codes < 5, (self.codes >= 5) & (self.codes < 9), self.codes == 9)
        bins = [self.codes == k for k in range(10)]
        for name, labels, masks in [("magnitude", SIZES, sizes), ("deciles", DECILES, bins)]:
            rows = {(r["group"], r["band"]): r for r in read("tables/"+name)}
            for j, stock in enumerate(CORE):
                for label, mask in zip(labels, masks, strict=True):
                    row = rows[stock, label]
                    x = self.d[j, mask[j]]
                    self.assertEqual(len(x), int(row["count"]))
                    assert_allclose([float(row[k]) for k in ("gain", "daily", "pct")],
                                    [x.sum(), x.sum()/350, 100*len(x)/350], atol=1e-12, rtol=0)
                    if len(x):
                        self.assertAlmostEqual(float(row["within"]), x.mean())
                    else:
                        self.assertEqual(row["within"], "")
            for label, mask in zip(labels, masks, strict=True):
                row = rows["All", label]
                self.assertEqual(int(row["merton_wins"]), ((self.d*mask).sum(axis=1) > 0).sum())
                self.assertAlmostEqual(float(row["daily"]), (self.d*mask).mean())
            self.assertAlmostEqual(sum(float(rows["All", k]["daily"]) for k in labels),
                                   0.08252825528395186, places=12)
        assert_array_equal([m.sum() for m in sizes], [5787, 4802, 961])
        assert_array_equal([((self.d*m).sum(axis=1) > 0).sum() for m in bins],
                           [33, 33, 33, 33, 33, 33, 23, 0, 0, 8])

    def test_both_margins(self):
        joint = read("tables/magnitude_regions")
        for field, name in [("band", "magnitude"), ("region", "regions")]:
            for r in read("tables/"+name):
                cells = [c for c in joint if c["group"] == r["group"] and c[field] == r[field]]
                self.assertEqual(len(cells), 3)
                self.assertEqual(sum(int(c["count"]) for c in cells), int(r["count"]))
                self.assertAlmostEqual(sum(float(c["gain"]) for c in cells), float(r["gain"]), places=10)

    def test_sensitivity_and_influence(self):
        for row in read("supplementary/magnitude_sensitivity"):
            q = int(row["lower_cutoff"])
            small = self.test <= np.percentile(self.train, q, axis=1)[:, None]
            large = self.test > self.cuts[:, -1:]
            mask = dict(zip(SIZES, (small, ~(small | large), large)))[row["band"]]
            sums = (self.d*mask).sum(axis=1)
            self.assertEqual(int(row["merton_wins"]), (sums > 0).sum())
            self.assertAlmostEqual(float(row["gain"]), sums.sum(), places=10)
        for row in read("supplementary/magnitude_influence"):
            mask = dict(zip(SIZES, size_masks(self.codes)), without_small=self.codes >= 5)[row["band"]]
            x = self.d*mask
            self.assertEqual(int(row["merton_wins"]), (x.sum(axis=1) > 0).sum())
            leave_out = [np.delete(x, j, axis=0).mean() for j in range(len(CORE))]
            self.assertAlmostEqual(float(row["min_daily_omit_one"]), min(leave_out))
            self.assertAlmostEqual(float(row["max_daily_omit_one"]), max(leave_out))
            top = np.partition(abs(x.ravel()), -10)[-10:].sum()
            self.assertAlmostEqual(float(row["top10_abs_share"]), top/abs(x).sum())

    def test_paired_intervals(self):
        rows = read("supplementary/magnitude_intervals")
        for length in (5, 10, 20):
            idx = block_indices(350, length)
            # Count how often each date occurs, then add over deciles within each draw.
            weights = np.array([np.bincount(v, minlength=350) for v in idx])/350
            dec = np.array([weights @ (self.d*(self.codes == k)).mean(axis=0) for k in range(10)])
            expected = dict(zip(DECILES, dec))
            for split in (4, 5, 6):
                suffix = "" if split == 5 else f"_p{10*split}"
                expected["small"+suffix] = dec[:split].sum(axis=0)
                expected["intermediate"+suffix] = dec[split:9].sum(axis=0)
            expected.update(large=dec[9], small_minus_large=expected["small"]-dec[9],
                            without_small=dec[5:].sum(axis=0))
            group = [r for r in rows if int(r["block_days"]) == length]
            self.assertEqual(set(expected), {r["band"] for r in group})
            for row in group:
                assert_allclose([float(row[k]) for k in ("low", "high")],
                                np.percentile(expected[row["band"]], [2.5, 97.5]), atol=1e-12, rtol=0)
