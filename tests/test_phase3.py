"""Check the Phase 3 calendar, fixed cutoffs and predictions independently."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm, poisson

import phase3
from src import gbm, merton
from src.data import load_panel


class Phase3Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates, cls.panel = load_panel()
        # Verify the exact arrays seen by both optimizers, including year boundaries.
        with patch.object(gbm, "fit", wraps=gbm.fit) as g, patch.object(merton, "fit", wraps=merton.fit) as m:
            cls.periods, cls.scores, cls.tails, cls.checks = phase3.experiment(cls.dates, cls.panel)
            cls.g_samples = [call.args[0] for call in g.call_args_list]
            cls.m_samples = [call.args[0] for call in m.call_args_list]

    def test_training_windows(self):
        self.assertEqual(len(self.g_samples), 8)
        self.assertEqual(len(self.m_samples), 20)
        self.assertEqual(list(map(str, self.dates[[503, 1004, 1506, 1507, -1]])),
                         ["2021-12-31", "2023-12-29", "2025-12-31", "2026-01-02", "2026-12-18"])
        for i, r in enumerate(self.panel.values()):
            windows = [r[:504], r[504:1005], r[1005:1507], r[:1005], r[:1507]]
            for j, train in enumerate(windows):
                assert_array_equal(self.m_samples[5*i+j], train)
            for j, train in enumerate(windows[-2:]):
                assert_array_equal(self.g_samples[2*i+j], train)

    def test_variance_and_optimization(self):
        self.assertEqual((len(self.periods), len(self.checks)), (12, 20))
        for row in self.checks:
            self.assertEqual((row["starts"], row["converged"], row["near_bound"]), (8, 8, "none"))
            self.assertGreaterEqual(row["within_1e_6_of_best"], 1)
            for pct in (50, 75, 125, 150):
                self.assertGreaterEqual(row[f"ll_loss_lambda_{pct}pct"], -1e-6)
        for r in self.periods + [s for s in self.scores if s["model"] == "Merton"]:
            jump = r["lambda_per_day"] * (r["mu_J_pct"]**2 + r["sigma_J_pct"]**2)
            self.assertAlmostEqual(r["jump_var_pct2"], jump)
            self.assertAlmostEqual(r["predicted_sd_pct"]**2, r["sigma_pct"]**2 + jump)

    def test_scores_and_fixed_thresholds(self):
        # Reference calculation with a longer, direct Poisson sum in decimal units.
        self.assertEqual((len(self.scores), len(self.tails)), (16, 48))
        for row in self.scores:
            key = row["stock"], row["model"], row["through"]
            r = self.panel[key[0]]
            test = r[1507:]
            u = np.percentile(abs(r[:1005]), [90, 95, 99])
            self.assertEqual(row["test_n"], 243)
            m, sd = row["m_pct"]/100, row["sigma_pct"]/100
            if key[1] == "GBM":
                train = r[:row["train_n"]]
                assert_allclose([m, sd], [train.mean(), train.std()])
                dist, weights = norm([m], [sd]), np.array([1.])
            else:
                k = np.arange(101)
                weights = poisson.pmf(k, row["lambda_per_day"])
                dist = norm(m + k*row["mu_J_pct"]/100, np.sqrt(sd**2 + k*(row["sigma_J_pct"]/100)**2))
            logp = np.log(dist.pdf(test[:, None]) @ weights)
            self.assertAlmostEqual(row["nll_2026"], -logp.mean(), places=9)
            self.assertAlmostEqual(row["test_ll_above90"], logp[abs(test) > u[0]].sum(), places=8)
            self.assertAlmostEqual(row["test_ll_at_or_below90"], logp[abs(test) <= u[0]].sum(), places=8)
            probs = (dist.cdf(-u[:, None]) + dist.sf(u[:, None])) @ weights
            rows = [a for a in self.tails if (a["stock"], a["model"], a["through"]) == key]
            self.assertEqual([a["percentile"] for a in rows], [90, 95, 99])
            for a, cutoff, p in zip(rows, u, probs):
                n = np.count_nonzero(abs(test) > cutoff)
                self.assertEqual(a["count"], n)
                actual = n / len(test)
                assert_allclose([a["cutoff_pct"], a["predicted_pct"], a["actual_pct"],
                                 a["absolute_error_pp"]], 100*np.array([cutoff, p, actual, abs(p-actual)]),
                                rtol=0, atol=1e-9)
