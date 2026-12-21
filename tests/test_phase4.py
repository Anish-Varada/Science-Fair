"""Independent numerical checks for the two Phase 4 decompositions."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import logsumexp
from scipy.stats import norm, poisson

import phase4 as p
from src import merton


def centered(fn, x, t):
    # Scale steps by the corresponding fitted SD for locations near zero.
    h = 1e-5 * t[[1, 1, 2, 4, 4]]
    return np.stack([(fn(x, t+v) - fn(x, t-v)) / (2*step)
                     for v, step in zip(np.diag(h), h)], axis=-1)


class Phase4Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(merton, "fit", side_effect=AssertionError("Phase 4 must not refit")):
            cls.samples = list(p.inputs())
            cls.sensitivity, cls.groups, cls.parts, cls.daily = p.experiment()

    def test_gradients_at_both_fits(self):
        for stock, _, test, u, old, new in self.samples:
            for t in (old, new):
                with self.subTest(stock=stock, rate=t[2]):
                    assert_allclose(p.tail_gradient(u, t), centered(merton.tail, u, t),
                                    atol=2e-9, rtol=1e-8)
                    score = p.log_gradient(test, t)
                    assert_allclose(score, centered(merton.logpdf, test, t), atol=1e-7, rtol=1e-8)
                    # Phase 1 returns a sum in logged scale/rate coordinates.
                    _, logged = merton.logpdf(test, t, gradient=True)
                    assert_allclose(score.sum(0)*[1, t[1], t[2], 1, t[4]], logged, atol=1e-10)

    def test_zero_rate_and_symmetry(self):
        _, _, _, u, t, _ = self.samples[0]
        t = t.copy()
        t[[0, 2, 3]] = 0
        grad = p.tail_gradient(u, t)
        assert_allclose(grad[:, [0, 3, 4]], 0, atol=1e-14)
        one = 2*norm.sf(u / np.hypot(t[1], t[4]))
        assert_allclose(grad[:, 2], one - 2*norm.sf(u/t[1]), atol=1e-14)
        assert_allclose(p.tail_gradient(0., t), np.zeros(5), atol=1e-14)
        with self.assertRaises(ValueError):
            p.log_gradient(u, t)

    def test_longer_mixture_and_path(self):
        # Independently evaluate 101 terms, including the largest observed returns.
        k = np.arange(101)
        for stock, _, test, u, old, new in self.samples:
            for t in (old, (old+new)/2, new):
                m, sd, rate, jump, jsd = t
                mixture = norm(m+k*jump, np.sqrt(sd**2+k*jsd**2))
                logw = poisson.logpmf(k, rate)
                reference = logsumexp(mixture.logpdf(test[:, None])+logw, axis=1)
                assert_allclose(merton.logpdf(test, t), reference, atol=1e-9, rtol=0)
                tail = (mixture.cdf(-u[:, None])+mixture.sf(u[:, None])) @ np.exp(logw)
                assert_allclose(merton.tail(u, t), tail, atol=2e-14, rtol=0)
            # Reverse integration with a longer support and different quadrature order.
            x, y = p.path_contributions(test, u, old, new, 64)
            a, b = p.path_contributions(test, u, new, old, 48)
            assert_allclose(x, -a, atol=1e-10, rtol=0)
            assert_allclose(y, -b, atol=1e-11, rtol=0)
            nodes, weights = np.polynomial.legendre.leggauss(40)
            extended = sum(w * p.log_gradient(test, old+(1+s)/2*(new-old), k)
                           for s, w in zip(nodes, weights)) * (new-old)/2
            assert_allclose(x, extended, atol=1e-10, rtol=0)

    def test_calendar_and_reconstruction(self):
        self.assertEqual(tuple(map(len, (self.sensitivity, self.groups, self.parts, self.daily))),
                         (12, 4, 8, 972))
        for stock, dates, test, u, old, new in self.samples:
            rows = [r for r in self.daily if r["stock"] == stock]
            assert_array_equal([r["date"] for r in rows], self.samples[0][1])
            self.assertEqual((str(dates[0]), str(dates[-1]), len(dates)),
                             ("2026-01-02", "2026-12-18", 243))
            above = abs(test) > u[0]
            assert_array_equal([r["group"] == "extreme" for r in rows], above)
            gain = merton.logpdf(test, new)-merton.logpdf(test, old)
            values = np.array([[r["C_"+k] for k in p.PARAMS] for r in rows])
            assert_allclose(values.sum(1), gain, atol=1e-10, rtol=0)
            summary, = [r for r in self.groups if r["stock"] == stock]
            for group, mask in [("ordinary", ~above), ("extreme", above)]:
                row, = [r for r in self.parts if r["stock"] == stock and r["group"] == group]
                assert_allclose([row["sum_"+k] for k in p.PARAMS], values[mask].sum(0), atol=1e-10)
                self.assertAlmostEqual(row["direct_mean"], gain[mask].mean(), places=11)
                self.assertAlmostEqual(summary[group+"_mass_change"] + summary[group+"_conditional_change"],
                                       gain[mask].sum(), places=10)
            s = [r for r in self.sensitivity if r["stock"] == stock]
            first = centered(merton.tail, u, old) @ (new-old)
            assert_allclose([r["first_order_pp"] for r in s], 100*first, atol=1e-7, rtol=0)
            for row in s:
                self.assertAlmostEqual(sum(row["path_pp_"+k] for k in p.PARAMS), row["exact_pp"], places=9)
                self.assertAlmostEqual(abs(row["first_order_pp"]-row["exact_pp"]), row["abs_error_pp"])
