"""Check the 33-stock study independently against its fixed inputs."""

import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.stats import bernoulli, norm, poisson

from src import evaluation as r
from src import visualization as figures


def table(name):
    return r.read(name if "/" in name else "tables/"+name)


def values(row, *keys):
    return [float(row[k]) for k in keys]


class StudyChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates, cls.panel, _ = r.panel()
        cls.manifest = {a["stock"]: a for a in table("asset_manifest")}
        cls.perf = {a["stock"]: a for a in table("model_performance")}
        cls.parts = {a["stock"]: a for a in table("likelihood_contributions")}
        cls.cal = {(a["stock"], int(a["percentile"])): a for a in table("extreme_calibration")}
        cls.daily = {}
        for s, x in cls.panel.items():
            row = cls.perf[s]
            g = values(row, "gbm_m", "gbm_sigma")
            t = values(row, *r.PARAMS)
            cls.daily[s] = r.advantage(x[1400:], g, t)

    def test_universe_and_training_only(self):
        self.assertEqual(Counter(r.CORE.values()), {k: 3 for k in r.SECTORS})
        self.assertEqual(len(r.CORE), 33)
        self.assertEqual(self.panel.keys()-r.CORE.keys(), {"GME", "SPY"})
        self.assertEqual(list(self.manifest), list(self.panel))
        assert_array_equal(self.dates[[0,1399,1400,-1]].astype(str),
                           ["2020-01-03", "2025-07-30", "2025-07-31", "2026-12-18"])
        ordered = sorted(r.CORE, key=lambda s: self.panel[s][:1400].std())
        for i, s in enumerate(ordered):
            self.assertEqual(self.manifest[s]["volatility"], r.GROUPS[i//11])
        for s, x in self.panel.items():
            self.assertEqual(len(x), 1750)
            train = x[:1400]
            cut = np.percentile(abs(train), [90, 95, 99])
            row = self.manifest[s]
            assert_allclose(values(row, "u90_pct", "u95_pct", "u99_pct"), 100*cut)
            assert_array_equal(values(row, "above_90", "above_95", "above_99"),
                               (abs(train[:, None]) > cut).sum(0))
            assert_allclose(values(row, "daily_sd_pct", "annual_sd_pct"),
                            100*train.std(ddof=1)*np.sqrt([1,252]))
            assert_allclose(values(self.perf[s], "gbm_m", "gbm_sigma"), [train.mean(), train.std()])
        with self.assertRaises(ValueError):
            r.fitted({"MSFT": self.panel["MSFT"]})

    def test_normalization_and_roots(self):
        for s, row in self.perf.items():
            t = values(row, *r.PARAMS)
            g = values(row, "gbm_m", "gbm_sigma")
            area, err = quad(lambda x: np.exp(r.merton.logpdf(x, t)), -np.inf, np.inf,
                             epsabs=1e-10, epsrel=1e-10)
            self.assertLess(err, 1e-8)
            self.assertAlmostEqual(area, 1, places=9)
            part = self.parts[s]
            span = float(part["domain_plus_minus_pct"])/100
            self.assertGreater(span, max(abs(self.panel[s])))
            roots = np.array([float(v)/100 for v in part["roots_pct"].split(" | ") if v])
            self.assertEqual(len(roots), int(part["crossings"]))
            assert_allclose(r.advantage(roots, g, t), 0, atol=1e-8)
            y = r.advantage(np.linspace(-span, span, 32001), g, t)
            self.assertEqual(np.count_nonzero(np.diff(np.signbit(y))), len(roots))
            edges = np.r_[-span, roots, span]
            mids = r.advantage((edges[:-1]+edges[1:])/2, g, t)
            self.assertEqual("".join(np.where(mids > 0, "M", "G")), part["regions_left_to_right"])
        # A wider normal versus a narrow one has two crossings, independent of the sample.
        roots, labels = r.crossings((0., .01), (0., .02, 0., 0., .01), .1)
        self.assertEqual((len(roots), labels), (2, "MGM"))

    def test_scores_and_original_benchmarks(self):
        attempts = table("supplementary/optimization")
        for s, row in self.perf.items():
            x = self.panel[s]
            test, d = x[1400:], self.daily[s]
            m, sd, rate, jump, jsd = values(row, *r.PARAMS)
            k = np.arange(101)
            mixture = norm(m+k*jump, np.sqrt(sd**2+k*jsd**2))
            log_m = np.log(mixture.pdf(test[:, None]) @ poisson.pmf(k, rate))
            log_g = norm.logpdf(test, x[:1400].mean(), x[:1400].std())
            assert_allclose(d, log_m-log_g, atol=1e-10, rtol=0)
            assert_allclose(values(row, "gbm_nll", "merton_nll", "mean_gain", "total_gain"),
                            [-log_g.mean(), -log_m.mean(), d.mean(), d.sum()], atol=1e-12, rtol=0)
            free = [a for a in attempts if a["ticker"] == s and a["search"] == "free"]
            self.assertEqual(len(free), 8)
            self.assertEqual(sum(a["converged"] == "True" for a in free), int(row["converged_of_8"]))
            ll = r.merton.logpdf(x[:1400], values(row, *r.PARAMS)).sum()
            self.assertAlmostEqual(ll, float(row["train_log_likelihood"]), places=8)
            mask = abs(test) > np.quantile(abs(x[:1400]), .9)
            assert_allclose(values(self.parts[s], "ordinary_sum", "extreme_sum", "total"),
                            [d[~mask].sum(), d[mask].sum(), d.sum()], atol=1e-12, rtol=0)

    def test_probabilities_and_occurrence(self):
        self.assertEqual(len(self.cal), 105)
        for (s, q), a in self.cal.items():
            x, row = self.panel[s], self.perf[s]
            u = np.percentile(abs(x[:1400]), q)
            hit = (abs(x[1400:]) > u).astype(int)
            self.assertEqual(hit.sum(), int(a["events"]))
            m, sd, rate, jump, jsd = values(row, *r.PARAMS)
            k = np.arange(101)
            comp = norm(m+jump*k, np.sqrt(sd**2+k*jsd**2))
            pm = (comp.sf(u)+comp.cdf(-u)) @ poisson.pmf(k, rate)
            normal = norm(*values(row, "gbm_m", "gbm_sigma"))
            pg = normal.cdf(-u)+normal.sf(u)
            assert_allclose(values(a, "gbm_pct", "merton_pct", "observed_pct"),
                            100*np.array([pg, pm, hit.mean()]), atol=2e-12, rtol=0)
            occ = (bernoulli.logpmf(hit, pm)-bernoulli.logpmf(hit, pg)).sum()
            self.assertAlmostEqual(float(a["occurrence"]), occ, places=9)
            self.assertAlmostEqual(float(a["conditional"])+float(a["occurrence"]),
                                   self.daily[s].sum(), places=11)
            if not hit.any():
                self.assertAlmostEqual(occ, 350*(np.log1p(-pm)-np.log1p(-pg)), places=10)
        self.assertEqual(self.cal["GME", 99]["events"], "0")

    def test_sector_balance_and_omissions(self):
        omitted = table("supplementary/leave_one_out")
        self.assertEqual({a["group"] for a in omitted}, set(r.CORE) | set(r.SECTORS))
        for a in omitted+table("sector_summary")[-2:]:
            key = a["group"]
            means = [np.mean([self.daily[s] for s in stocks.split() if s != key])
                     for sector, (_, stocks) in r.SECTORS.items() if sector != key]
            self.assertAlmostEqual(np.mean(means), float(a["mean_gain"]), places=12)
        for group in table("volatility_summary"):
            stocks = [s for s in r.CORE if self.manifest[s]["volatility"] == group["group"]]
            self.assertEqual(len(stocks), 11)
            for q in (90,95,99):
                for model in ("gbm","merton"):
                    err = [float(self.cal[s,q][model+"_error_pp"]) for s in stocks]
                    self.assertAlmostEqual(np.mean(err), float(group[f"{model}_mae{q}_pp"]), places=12)

    def test_calendar_bootstrap_and_plot_inputs(self):
        rows = table("supplementary/block_intervals")
        groups = {a["group"]: a for a in table("volatility_summary")}
        for row in rows:
            key, length = row["group"], int(row["block_days"])
            if key in self.perf:
                self.assertAlmostEqual(float(row["total"]), float(self.perf[key]["mean_gain"]), places=12)
            if key in groups:
                for name in ("ordinary", "extreme"):
                    self.assertAlmostEqual(float(row[name]), float(groups[key][name+"_daily"]), places=12)
            if key != "Core by sector":
                continue
            idx = r.block_indices(350, length)
            assert_array_equal(idx, r.block_indices(350, length))
            self.assertEqual(idx.shape, (2000,350))
            # Same dates in every series. Average the resampled scores across stocks last.
            reps = np.mean([self.daily[s][idx].mean(axis=1) for s in r.CORE], axis=0)
            assert_allclose(values(row, "total_lo", "total_hi"), np.percentile(reps,[2.5,97.5]),
                            atol=1e-12, rtol=0)

    def test_figure_values(self):
        # Inspect the plotted data before export, independently of the file hashes.
        with patch.object(figures, "finish") as finish:
            training = {s: x[:1400] for s, x in self.panel.items()}
            figures.render(r.ROOT/"figures/main", training, r.fitted(training))
        self.assertEqual(finish.call_count, 6)
        training_fig, performance, parts, deciles, region, calibration = [call.args[0] for call in finish.call_args_list]
        try:
            ax = performance.axes[0]
            markers = [line for line in ax.lines if len(line.get_xdata()) == 1]
            ci = {a["group"]: a for a in table("supplementary/block_intervals")
                  if a["block_days"] == "5"}
            self.assertEqual(len(markers), len(r.CORE))
            for i, stock in enumerate(r.CORE):
                self.assertAlmostEqual(markers[i].get_xdata()[0], float(ci[stock]["total"]), places=12)
                segment = ax.collections[i].get_segments()[0]
                assert_allclose(segment[:, 0], values(ci[stock], "total_lo", "total_hi"))
            for fig, name, length in [(parts, "magnitude", "get_height"), (deciles, "deciles", "get_height")]:
                rows = [a for a in table(name) if a["group"] == "All"]
                bars = fig.axes[0].patches
                assert_allclose([getattr(bar, length)() for bar in bars], [float(a["daily"]) for a in rows])
            self.assertIn("TSLA", region.axes[0].get_title())
            expected = [float(row["estimate"]) for row in table("supplementary/region_intervals")
                        if row["group"] == "All" and row["block_days"] == "5"
                        and row["metric"] in ("central", "intermediate", "tails", "net")]
            assert_allclose([b.get_height() for b in region.axes[1].patches], expected)
            for ax, q in zip(calibration.axes, (90, 95, 99), strict=True):
                errors = [float(row[f"{model}_mae{q}_pp"]) for model in ("gbm", "merton")
                          for row in table("volatility_summary")]
                assert_allclose([bar.get_height() for bar in ax.patches], errors)
        finally:
            for fig in (training_fig, performance, parts, deciles, region, calibration):
                figures.plt.close(fig)
