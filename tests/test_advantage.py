"""Independent checks for the paper's comparison of frozen Phase 2 distributions."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm, poisson

import advantage as a


def numbers(row, *keys):
    return [float(row[key]) for key in keys]


class AdvantageChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(a.gbm, "fit", side_effect=AssertionError("Unexpected GBM refit")), \
             patch.object(a.merton, "fit", side_effect=AssertionError("Unexpected Merton refit")):
            cls.samples = list(a.samples())
        cls.tables = {s: a.read("advantage_"+s)
                      for s in ("decomposition", "shape", "tails", "intervals")}

    def test_phase2_totals_and_groups(self):
        self.assertEqual(len(self.samples), 4)
        for (stock, x, g, t, u, d, _), ref, row in zip(
                self.samples, a.read("phase2_performance"), self.tables["decomposition"], strict=True):
            self.assertEqual((ref["Stock"], row["stock"], len(x)), (stock, stock, 350))
            assert_allclose(d.mean(), float(ref["GBM NLL"])-float(ref["Merton NLL"]),
                            atol=1e-12, rtol=0)
            mask = abs(x) > u[0]
            for key, values in (("ordinary", d[~mask]), ("extreme", d[mask])):
                assert_allclose(numbers(row, key+"_days", key+"_sum", key+"_conditional_mean",
                                        key+"_merton_wins"),
                                [len(values), values.sum(), values.mean(), (values > 0).sum()],
                                atol=1e-12, rtol=0)
            assert_allclose(numbers(row, "total_sum", "daily_mean"),
                            [sum(numbers(row, "ordinary_sum", "extreme_sum")), d.mean()],
                            atol=1e-12, rtol=0)
        # Equality falls in the ordinary group.
        r = a.decomposition("test", np.array([-.1,.1,.2]), np.array([1.,2.,-1.]), .1)
        self.assertEqual((r["ordinary_sum"], r["extreme_sum"]), (3., -1.))

    def test_direct_density_moments_and_crossings(self):
        k = np.arange(101)
        for (stock, x, g, t, u, d, _), row in zip(self.samples, self.tables["shape"], strict=True):
            m, sd, rate, jump, jsd = t
            w = poisson.pmf(k, rate)
            means, var = m+k*jump, sd**2+k*jsd**2
            roots = np.array(numbers(row, *(f"crossing_{i}_pct" for i in range(1,5))))/100
            grid = np.r_[x, 0., roots, np.linspace(*a.LIMITS[stock], 501)/100]
            density = norm.pdf(grid[:, None], means, np.sqrt(var)) @ w
            ratio = np.log(density/norm.pdf(grid, *g))
            assert_allclose(a.advantage(grid, g, t), ratio, atol=1e-11, rtol=0)
            assert_allclose(ratio[len(x)+1:len(x)+5], 0, atol=1e-10)
            assert_allclose(numbers(row, "variance_decimal", "zero_jump_pct",
                                    "weighted_zero_to_gbm_at_zero", "merton_to_gbm_at_zero"),
                            [w @ (var+means**2)-(w @ means)**2, 100*w[0],
                             w[0]*norm.pdf(0,m,sd)/norm.pdf(0,*g), np.exp(ratio[len(x)])],
                            atol=1e-12, rtol=0)
            bins = np.digitize(x, roots)
            for name, mask in (("outer", (bins == 0) | (bins == 4)),
                               ("central", bins == 2), ("middle", bins % 2 == 1)):
                assert_allclose(numbers(row, name+"_days", name+"_sum"),
                                [mask.sum(), d[mask].sum()], atol=1e-12, rtol=0)

    def test_tail_mass_and_observed_density(self):
        self.assertEqual(len(self.tables["tails"]), 12)
        for row, old in zip(self.tables["tails"], a.read("phase2_extremes"), strict=True):
            self.assertEqual(row["stock"], old["Stock"])
            self.assertEqual(row["percentile"]+"%", old["Percentile"])
            self.assertEqual(row["extreme_days"], old["Observed exceedances"])
            obs, g, m, n = numbers(row, "observed_pct", "gbm_pct", "merton_pct", "extreme_days")
            assert_allclose([float(row["cutoff_pct"]), obs, g, m],
                            [float(old[k].strip("%")) for k in ("Cutoff", "Actual", "GBM", "Merton")],
                            atol=5e-5, rtol=0)
            assert_allclose(numbers(row, "gbm_error_pp", "merton_error_pp", "log_mass_term"),
                            [abs(g-obs), abs(m-obs), n*np.log(m/g)], atol=1e-12, rtol=0)
            assert_allclose(sum(numbers(row, "log_mass_term", "within_tail_term")),
                            float(row["extreme_sum"]), atol=1e-12, rtol=0)
            if not n:
                self.assertEqual(row["extreme_conditional_mean"], "")
                self.assertEqual(float(row["extreme_sum"]), 0)

    def test_paired_intervals(self):
        self.assertEqual(len(self.tables["intervals"]), 12)
        for stock, x, _, _, u, d, _ in self.samples:
            for b in (5, 10, 20):
                row, = [r for r in self.tables["intervals"]
                        if r["stock"] == stock and int(r["block_days"]) == b]
                n = len(x)
                rng = np.random.default_rng([20261221, n, b])
                starts = rng.choice(n-b+1, size=(2000, (n+b-1)//b))
                idx = np.concatenate([starts[:, j:j+1]+np.arange(b)
                                      for j in range(starts.shape[1])], axis=1)[:, :n]
                assert_array_equal(idx, a.block_indices(n, b))
                extreme = abs(x) > u[0]
                self.assertEqual(int(row["zero_extreme_samples"]), (~extreme[idx].any(axis=1)).sum())
                for name, daily in (("ordinary", np.where(extreme, 0, d)),
                                    ("extreme", np.where(extreme, d, 0)), ("total", d)):
                    ci = np.percentile(daily[idx].mean(axis=1), [2.5, 97.5])
                    assert_allclose(numbers(row, name+"_contribution", name+"_lower95",
                                            name+"_upper95"), [daily.mean(), *ci],
                                    atol=1e-13, rtol=0)
                    self.assertEqual(row[name+"_excludes_zero"], str(ci[0] > 0 or ci[1] < 0))
