"""Independent checks for the paper's comparison of frozen Phase 2 distributions."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import bernoulli, norm, poisson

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

    def test_occurrence_and_conditional_scores(self):
        saved = a.read("advantage_occurrence")
        self.assertEqual(len(saved), 12)
        for stock, x, g, t, u, d, rows in self.samples:
            ref, = [r for r in self.tables["decomposition"] if r["stock"] == stock]
            for c, row in zip(u, rows, strict=True):
                q = round(100*float(row["level"]))
                result, = [r for r in saved if r["stock"] == stock and int(r["percentile"]) == q]
                tail, = [r for r in self.tables["tails"]
                         if r["stock"] == stock and int(r["percentile"]) == q]
                event = abs(x) > c
                pg, pm = a.gbm.tail(c, *g), a.merton.tail(c, t)
                occ, cond = a.score_split(x, g, t, c, pg, pm)
                # Independent Bernoulli score, including all non-events.
                binary = bernoulli.logpmf(event.astype(int), pm)-bernoulli.logpmf(event.astype(int), pg)
                assert_allclose(occ, binary, atol=1e-13, rtol=0)
                assert_allclose(occ+cond, d, atol=1e-13, rtol=0)
                assert_allclose([occ[event].sum(), cond[event].sum()],
                                numbers(tail, "log_mass_term", "within_tail_term"), atol=1e-12, rtol=0)
                assert_allclose(numbers(result, "events", "n", "gbm_pct", "merton_pct",
                                        "occurrence", "conditional", "total"),
                                [event.sum(), len(x), 100*pg, 100*pm, binary.sum(), cond.sum(),
                                 float(ref["total_sum"])], atol=1e-12, rtol=0)
                assert_allclose(occ.sum()+cond.sum(), float(ref["total_sum"]), atol=1e-12, rtol=0)
                if q == 90:
                    assert_allclose([(occ+cond)[mask].sum() for mask in (~event, event)],
                                    numbers(ref, "ordinary_sum", "extreme_sum"), atol=1e-12, rtol=0)
                if not event.any():
                    self.assertAlmostEqual(occ.sum(), len(x)*np.log((1-pm)/(1-pg)), places=12)

    def test_nvda_largest_extreme(self):
        _, x, g, t, u, d, rows = next(r for r in self.samples if r[0] == "NVDA")
        event = abs(x) > u[0]
        i = np.flatnonzero(event)[d[event].argmax()]
        self.assertEqual(str(a.load_panel()[0][-len(x):][i]), "2026-11-23")
        self.assertAlmostEqual(d[i]/d[event].sum(), .95017717, places=7)
        occ, cond = a.score_split(x, g, t, u[0], *numbers(rows[0], "gbm_prob", "merton_prob"))
        assert_allclose([occ[i], cond[i], d.sum()-d[i]],
                        [-.20417827, 20.34723546, 20.34832616], atol=1e-8, rtol=0)
        # At the highest cutoff log score and absolute frequency error rank the fits differently.
        pg, pm = numbers(rows[-1], "gbm_prob", "merton_prob")
        rare, _ = a.score_split(x, g, t, u[-1], pg, pm)
        freq = (abs(x) > u[-1]).mean()
        self.assertLess(abs(pg-freq), abs(pm-freq))
        self.assertGreater(rare.sum(), 0)
        self.assertLess(rare.sum()-rare[i], 0)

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
