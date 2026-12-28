"""Independent checks of the sign regions, joint cells and baseline estimates."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm, poisson

from src import evaluation as study
from src import decomposition as regions
from src.data import CORE, split_returns
from src.validation import block_indices


class RegionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, panel, _ = study.panel()
        training = {s: x[:1400] for s, x in panel.items()}
        with patch.object(study.merton, "fit", side_effect=AssertionError("refit")):
            cls.models = study.fitted(training)
        cls.panel = panel
        cls.daily = []
        cls.parts = {r["stock"]: r for r in study.read("tables/likelihood_contributions")}
        cls.roots = {}
        for s in CORE:
            test = panel[s][1400:]
            g, t, *_ = cls.models[s]
            roots, signs = regions.crossings(g, t, 2.)
            if signs != "MGMGM":
                raise AssertionError(s)
            cls.roots[s] = roots
            d = regions.advantage(test, g, t)
            a, b, c, e = roots
            central = (b < test) & (test < c)
            outer = (test < a) | (test > e)
            cls.daily.append(np.column_stack([d*central, d*~(central|outer), d*outer]))
        cls.daily = np.array(cls.daily)

    def test_october_scores(self):
        core = study.read("tables/sector_summary")[-1]
        for key, expected in (("merton_wins", 32), ("ordinary_positive", 33),
                              ("extreme_positive", 8), ("merton_closer90", 28),
                              ("merton_closer95", 18), ("merton_closer99", 9)):
            self.assertEqual(int(core[key]), expected)
        assert_allclose([float(core[k]) for k in ("mean_gain", "ordinary_daily", "extreme_daily")],
                        [0.08252825528395186, 0.09436269219262863, -0.011834436908676782],
                        atol=1e-12, rtol=0)

    def test_split_and_no_leakage(self):
        for s in CORE:
            x = self.panel[s]
            train, test, cuts = split_returns(x)
            changed = np.r_[train, np.full(350, .4)]
            assert_array_equal(split_returns(changed)[2], cuts)
            assert_array_equal(train, x[:1400])
            assert_array_equal(test, x[1400:])
            _, parts, _, _, roots = study.evaluate(s, changed, self.models[s])
            assert_array_equal(roots, self.roots[s])
            self.assertEqual(parts["extreme_days"], 350)

    def test_extended_poisson_sum_and_signs(self):
        for s, roots in self.roots.items():
            g, (m, sd, rate, jump, jsd), *_ = self.models[s]
            k = np.arange(101)
            pdf = norm.pdf(roots[:, None], m+k*jump, np.sqrt(sd**2+k*jsd**2))
            assert_allclose(np.log(pdf @ poisson.pmf(k, rate)), norm.logpdf(roots, *g),
                            atol=1e-9, rtol=0)
            self.assertFalse(np.isin(self.panel[s][1400:], roots).any())
            assert_array_equal(np.sign(self.daily[list(CORE).index(s)].sum(axis=0))[:2], [1, -1])

    def test_boundaries_empty_and_numerical_stability(self):
        roots = np.array([-2., -1., 1., 2.])
        assert_array_equal(regions.classify(roots, roots, np.zeros(4)), [1, 0, 1, 2])
        self.assertEqual(regions.metrics(roots > 5, roots)["within"], "")
        self.assertEqual(regions.contributions("empty", [0, -1, 0])["center_share"], "")
        with self.assertRaises(ValueError):
            regions.classify(roots, roots[:2], roots)
        g, t, *_ = self.models["TSLA"]
        self.assertTrue(np.isfinite(regions.advantage(np.array([-10., 10.]), g, t)).all())
        assert_allclose(regions.advantage(roots, (0, 1), (0, 1, 0, 0, 1)), 0, atol=1e-12)

    def test_each_joint_cell_and_both_margins(self):
        joint = {(a["group"], a["region"], a["band"]): a
                 for a in study.read("tables/magnitude_regions")}
        rows = {(a["group"], a["region"]): a for a in study.read("tables/regions")}
        for j, s in enumerate(CORE):
            x = self.panel[s]
            hit = abs(x[1400:]) > np.percentile(abs(x[:1400]), 90)
            d = self.daily[j]
            self.assertEqual(np.count_nonzero(d), 350)
            for k, region in enumerate(regions.REGIONS):
                for flag, category in enumerate(("ordinary", "extreme", None)):
                    if category:
                        bands = ["large", "extreme"] if flag else ["small", "intermediate"]
                        cells = [joint[s, region, band] for band in bands]
                        row = {k: sum(float(cell[k]) for cell in cells)
                               for k in ("count", "pct", "gain", "daily")}
                        row["within"] = row["gain"]/row["count"] if row["count"] else ""
                    else:
                        row = rows[s, region]
                    values = d[:, k] if category is None else d[hit == flag, k]
                    n = np.count_nonzero(values)
                    self.assertEqual(int(row["count"]), n)
                    assert_allclose([float(row[m]) for m in ("pct", "gain", "daily")],
                                    [100*n/350, values.sum(), values.sum()/350], atol=1e-12)
                    if n:
                        self.assertAlmostEqual(float(row["within"]), values.sum()/n)
                    else:
                        self.assertEqual(row["within"], "")
            for flag, key in enumerate(("ordinary_sum", "extreme_sum")):
                self.assertAlmostEqual(d[hit == flag].sum(), float(self.parts[s][key]), places=10)
        assert_array_equal(np.count_nonzero(self.daily, axis=(0, 1)), [7894, 3505, 151])
        self.assertEqual(sum(int(joint["All", "intermediate", b]["count"])
                             for b in ("large", "extreme")), 810)

    def test_aggregate_and_synchronized_intervals(self):
        c, i, t = self.daily.sum(axis=1).T
        assert_array_equal([sum(c > t), sum(i+t > 0), sum(c+i > 0)], [31, 1, 24])
        row = study.read("tables/region_groups")[0]
        self.assertAlmostEqual(float(row["center_share"]), c.sum()/(c+t).sum())
        self.assertAlmostEqual(float(row["stock_mean_share"]), np.mean(c/(c+t)))
        for length in (5, 10, 20):
            idx = block_indices(350, length)
            diff = self.daily[:, :, 0] - self.daily[:, :, 2]
            boot = np.mean([v[idx].mean(axis=1) for v in diff], axis=0)
            row = next(r for r in study.read("supplementary/region_intervals")
                       if r["group"] == "All" and r["metric"] == "center_minus_tails"
                       and int(r["block_days"]) == length)
            assert_allclose([float(row[k]) for k in ("low", "high")],
                            np.percentile(boot, [2.5, 97.5]), atol=1e-12, rtol=0)

    def test_groups_and_influence(self):
        manifest = {r["stock"]: r for r in study.read("tables/asset_manifest")}
        for row in study.read("tables/region_groups"):
            key = row["group"]
            ix = [j for j, s in enumerate(CORE)
                  if key in ("All", CORE[s], manifest[s]["volatility"])]
            self.assertEqual(int(row["stocks"]), len(ix))
            c, i, t = self.daily[ix].sum(axis=1).T
            assert_allclose([float(row[k]) for k in ("central", "intermediate", "tails", "net",
                                                      "without_center", "without_tails")],
                            [a.sum() for a in (c, i, t, c+i+t, i+t, c+i)], atol=1e-10, rtol=0)
            self.assertAlmostEqual(float(row["offset_share"]), -i.sum()/(c+t).sum())
            self.assertAlmostEqual(float(row["center_share"]), c.sum()/(c+t).sum())
            self.assertAlmostEqual(float(row["stock_mean_share"]), np.mean(c/(c+t)))
            assert_array_equal([int(row[k]) for k in ("center_gt_tails", "wins_no_center", "wins_no_tails")],
                               [sum(c > t), sum(i+t > 0), sum(c+i > 0)])
        for j, row in enumerate(study.read("supplementary/influence")):
            values = abs(self.daily[:, :, j])
            for n in (1, 5, 10, 20):
                top = np.partition(values.ravel(), -n)[-n:].sum()
                self.assertAlmostEqual(float(row[f"top_{n}_share"]), top/values.sum())
            self.assertAlmostEqual(float(row["stock_share"]), values.sum(axis=1).max()/values.sum())
        for j, row in enumerate(study.read("supplementary/region_omissions")):
            c, i, t = np.delete(self.daily, j, axis=0).sum(axis=(0, 1))
            self.assertAlmostEqual(float(row["center_share"]), c/(c+t))
            self.assertAlmostEqual(float(row["net"]), c+i+t)

    def test_figures_exist_and_are_readable(self):
        from PIL import Image
        folder = study.ROOT/"figures/main"
        self.assertEqual(len(list(folder.glob("*.pdf"))), 6)
        for pdf in folder.glob("*.pdf"):
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
            with Image.open(pdf.with_suffix(".png")) as image:
                self.assertGreater(min(image.size), 1600)
                self.assertGreater(image.info["dpi"][0], 350)
                image.verify()
