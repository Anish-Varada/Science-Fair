"""Check paired resampling, fixed-probability scores, and the saved profile maximizers."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

import validation as v


class ValidationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(v.merton, "fit", side_effect=AssertionError("Do not refit for scoring")):
            cls.ci, cls.events = v.predictions()

    def test_paired_moving_blocks(self):
        _, _, test, _, old, new = next(v.inputs())
        a, b = v.merton.logpdf(test, new), v.merton.logpdf(test, old)
        for length in v.BLOCKS:
            idx = v.block_indices(len(test), length)
            self.assertEqual(idx.shape, (2000, 243))
            assert_array_equal(idx, v.block_indices(len(test), length))
            self.assertFalse(np.array_equal(idx, v.block_indices(len(test), length, seed=1)))
            self.assertTrue(np.all((idx >= 0) & (idx < len(test))))
            # Start a new block only at a multiple of length, even for a partial last block.
            interior = np.arange(1, len(test)) % length != 0
            self.assertTrue(np.all(np.diff(idx, axis=1)[:, interior] == 1))
            paired = a[idx].mean(1) - b[idx].mean(1)
            assert_allclose((a-b)[idx].mean(1), paired, atol=1e-14, rtol=0)
            row, = [r for r in self.ci if r["comparison"] == v.COMPARISONS[1]
                    and r["stock"] == "TSLA" and r["block_days"] == length]
            assert_allclose([row["lower95"], row["upper95"]], np.percentile(paired, [2.5, 97.5]),
                            atol=1e-14, rtol=0)

    def test_saved_intervals_and_brier_scores(self):
        saved = v.read("validation_likelihood") + v.read("validation_block_sensitivity")
        self.assertEqual(len(self.ci), len(saved))
        self.assertEqual(len(saved), 24)
        for r in self.ci:
            a, = [q for q in saved if (q["stock"], q["comparison"], int(q["block_days"])) ==
                  (r["stock"], r["comparison"], r["block_days"])]
            for name in ("mean_gain", "lower95", "upper95"):
                self.assertAlmostEqual(r[name], float(a[name]), places=12)
            self.assertEqual(a["excludes_zero"], str(not r["lower95"] <= 0 <= r["upper95"]))
        self.assertEqual(len(self.events), 12)
        for r in self.events:
            q = r["events"]/r["n"]
            p = np.array([r["gbm_pct"], r["merton_pct"]])/100
            scores = np.array([r["gbm_brier"], r["merton_brier"]])
            assert_allclose(scores, (p-q)**2 + q*(1-q), atol=1e-14, rtol=0)
            self.assertEqual(np.argmin(scores), np.argmin(abs(p-q)))
            self.assertAlmostEqual(r["gbm_minus_merton"], scores[0]-scores[1])

    def test_profile_grid(self):
        dates, panel = v.load_panel()
        grid = v.read("validation_profile_grid")
        diagnostics = v.read("phase3_diagnostics")
        summaries = v.summarize(grid)
        self.assertEqual(len(summaries), 8)
        for a in summaries:
            stock, period = a["stock"], a["period"]
            rows = [r for r in grid if (r["stock"], r["period"]) == (stock, period)]
            train = panel[stock][(dates >= np.datetime64(a["start"])) & (dates <= np.datetime64(a["end"]))]
            old, = [q for q in diagnostics if q["stock"] == stock and q["period"] == period]
            self.assertEqual(len(train), int(old["n"]))
            self.assertAlmostEqual(a["minimum_at"], float(a["lambda_hat"]), places=6)
            self.assertAlmostEqual(a["minimum_lr"], 0, places=6)
            for r in rows:
                theta = np.array([float(r[k]) for k in ("m", "sigma", "fixed_lambda", "mu_J", "sigma_J")])
                self.assertTrue(1e-7 <= theta[2] <= 10)
                self.assertGreaterEqual(theta[1]/train.std(), .01-1e-12)
                self.assertGreaterEqual(theta[4]/train.std(), .0001-1e-12)
                ll = v.merton.logpdf(train, theta).sum()
                self.assertAlmostEqual(ll, float(r["profile_ll"]), places=8)
                loss = float(old["train_log_likelihood"])-ll
                self.assertGreaterEqual(loss, -1e-6)
                self.assertAlmostEqual(2*loss, float(r["lr"]), places=6)
                self.assertGreaterEqual(int(r["converged"]), 2)
                self.assertEqual(int(r["starts"]) > int(r["converged"]), bool(r["failures"]))

    def test_fixed_fit_respects_saved_optimum(self):
        dates, panel = v.load_panel()
        for stock in ("TSLA", "GME"):
            r = panel[stock][(dates >= np.datetime64("2024-01-01")) & (dates < np.datetime64("2026-01-01"))]
            a, = [q for q in v.read("phase3_parameters") if q["stock"] == stock and q["period"] == "2024-2025"]
            start = np.array([float(a[k]) for k in ("m_pct", "sigma_pct", "mu_J_pct", "sigma_J_pct")])
            rate = float(a["lambda_per_day"])
            ok, ll, theta, _ = v.fixed_fit(r/r.std(), r.std(), rate, start/(100*r.std()))
            self.assertTrue(ok)
            self.assertEqual(theta[2], rate)
            self.assertAlmostEqual(ll, float(a["train_log_likelihood"]), places=6)
            self.assertGreaterEqual(ll, norm.logpdf(r, *v.gbm.fit(r)).sum()-1e-6)
