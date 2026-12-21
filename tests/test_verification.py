"""Independent checks for the final tables, frozen inputs and reproduction guardrails."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm, poisson

import reproduce
import verification as v
from src.data import DATA, load_panel, load_returns, split_returns


class FinalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates, cls.panel = load_panel()

    def test_prices_and_calendar(self):
        reproduce.check_data()
        raw = np.genfromtxt(DATA/"daily.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
        self.assertEqual(len(raw), 4*1751)
        for stock, r in self.panel.items():
            rows = raw[raw["ticker"] == stock]
            days = rows["date"].astype("datetime64[D]")
            self.assertEqual(len(np.unique(days)), 1751)
            self.assertTrue(np.all(days[1:] > days[:-1]))
            assert_array_equal(days[1:], self.dates)
            adj = rows["adjusted_close_usd"]
            close = rows["split_adjusted_close_usd"]
            dividends = rows["cash_dividend_usd"]
            self.assertTrue(np.all(np.isfinite(adj) & (adj > 0) & (close > 0)))
            assert_allclose(np.diff(np.log(adj)), r, atol=2e-15, rtol=0)
            assert_allclose(np.log(close[1:]/(close[:-1]-dividends[1:])), r, atol=1e-6, rtol=0)
            self.assertEqual(np.sum(dividends > 0), 28 if stock in ("ED", "NVDA") else 0)
            splits = {"TSLA": [5, 3], "NVDA": [4, 10], "GME": [4], "ED": []}
            assert_array_equal(rows["split_factor"][rows["split_factor"] > 1], splits[stock])
        old_dates, old_r = load_returns()
        assert_array_equal(self.dates[:1507], old_dates)
        assert_array_equal(self.panel["TSLA"][:1507], old_r)

    def test_historical_windows_and_cutoffs(self):
        for stock, r in [("pilot", load_returns()[1]), *self.panel.items()]:
            train, test, cut = split_returns(r)
            self.assertEqual(len(train), 1205 if stock == "pilot" else 1400)
            self.assertFalse(np.shares_memory(train, test))
            self.assertLess(self.dates[len(train)-1], self.dates[len(train)])
            assert_allclose(cut, np.percentile(abs(train), [90, 95, 99]))
            if stock != "pilot":
                assert_allclose(v.reference(stock, self.dates, r), np.percentile(abs(r[:1005]), [90,95,99]))
                self.assertLess(self.dates[1506], self.dates[1507])

    def test_profile_probabilities(self):
        grid = v.read("validation_profile_grid")
        table = v.read("verification_prediction_stability")
        self.assertEqual(len(table), 72)
        k = np.arange(101)
        for stock in ("TSLA", "GME"):
            u = np.percentile(abs(self.panel[stock][:1005]), [90, 95, 99])
            for a, b in v.WINDOWS:
                period = f"{a}-{b}"
                group = [r for r in grid if (r["stock"], r["period"]) == (stock, period)]
                m, sd, rate, jump, jsd = np.array([[float(r[s]) for s in v.PARAMETERS]
                                                  for r in group]).T[:, :, None]
                dist = norm(m + k*jump, np.sqrt(sd**2 + k*jsd**2))
                weights = poisson.pmf(k, rate)
                probs = np.array([100*((dist.sf(c)+dist.cdf(-c))*weights).sum(1) for c in u])
                gap = np.array([float(r["lr"]) for r in group])
                for row in table:
                    if (row["stock"], row["period"]) != (stock, period):
                        continue
                    keep = gap <= float(row["max_gap"])
                    p = probs[[90,95,99].index(int(row["percentile"])), keep]
                    self.assertEqual(len(p), int(row["fits"]))
                    assert_allclose([float(row[q]) for q in ("min_pct","max_pct","spread_pp")],
                                    [p.min(), p.max(), np.ptp(p)], atol=2e-12, rtol=0)
                    assert_allclose(float(row["lambda_ratio"]), rate[keep].max()/rate[keep].min())
                    assert_allclose(float(row["probability_ratio"]), p.max()/p.min(), rtol=1e-7)

    def test_contributions_and_zero_events(self):
        rows = v.read("verification_contributions")
        self.assertEqual(len(rows), 12)
        daily = v.read("phase4_daily")
        for stock in self.panel:
            sub = [r for r in daily if r["stock"] == stock]
            d = np.array([float(r["change"]) for r in sub])
            e = np.array([r["group"] == "extreme" for r in sub])
            for length in v.BLOCKS:
                row, = [a for a in rows if a["stock"] == stock and int(a["block_days"]) == length]
                idx = v.block_indices(len(d), length)
                for name, mask in (("ordinary", ~e), ("extreme", e)):
                    draws = np.where(mask[idx], d[idx], 0).sum(1)/len(d)
                    assert_allclose([float(row[name+"_"+k]) for k in
                                     ("contribution","conditional_mean","lower95","upper95")],
                                    [d[mask].sum()/len(d), d[mask].mean(), *np.quantile(draws, [.025,.975])],
                                    atol=1e-13, rtol=0)
                self.assertEqual(int(row["zero_extreme_samples"]), np.sum(e[idx].sum(1)==0))
            ordinary_only = np.flatnonzero(~e)[None, :]
            ordinary, tail, total, counts = v.resample(d, e, ordinary_only)
            assert_array_equal(ordinary, total)
            assert_array_equal([tail[0], counts[0]], [0, 0])

    def test_reproduction_rejects_changed_inputs_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"data"
            folder.mkdir()
            a, b = folder/"first.csv", folder/"copy.csv"
            a.write_text("label,score\nTSLA,0.25\n")
            (folder/"SHA256SUMS").write_text(f"{reproduce.digest(a)}  first.csv\n")
            reproduce.check_data(Path(tmp))
            b.write_bytes(a.read_bytes())
            reproduce.compare_csv(a, b)
            a.write_text("label,score\nTSLA,0.35\n")
            with self.assertRaises(ValueError):
                reproduce.check_data(Path(tmp))
            with self.assertRaises(ValueError):
                reproduce.compare_csv(a, b)
            a.write_text("label,score\n")
            with self.assertRaises(ValueError):
                reproduce.compare_csv(a, b)
