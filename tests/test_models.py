"""Run from the repository root with python -m unittest discover -s tests -v."""

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.stats import norm, poisson

from src import gbm, merton
from src.data import load_panel, load_returns, split_returns


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dates, cls.returns = load_returns()
        cls.train, cls.test, cls.u = split_returns(cls.returns)
        cls.g = gbm.fit(cls.train)
        cls.theta, cls.fits, _ = merton.fit(cls.train)

    def test_training_only(self):
        self.assertEqual((len(self.train), len(self.test)), (1205, 302))
        self.assertEqual(str(self.dates[len(self.train)]), "2024-10-17")
        changed = self.returns.copy()
        changed[len(self.train):] *= 10
        train, _, cutoffs = split_returns(changed)
        assert_allclose(cutoffs, self.u)
        assert_allclose(train, self.train)
        m, sd = self.g
        assert_allclose(sd**2, ((train - m)**2).sum() / len(train))

    def test_fit_and_truncation(self):
        m, sd, rate, jump, jsd = self.theta
        self.assertTrue(np.all(np.isfinite(self.theta)) and sd > 0 and jsd > 0 and rate >= 0)
        self.assertGreaterEqual(sum(ok for ok, _, _ in self.fits), 2)
        self.assertGreaterEqual(merton.logpdf(self.train, self.theta).sum(),
                                norm.logpdf(self.train, *self.g).sum() - 1e-8)
        k_max = len(merton.components(*self.theta)[0]) - 1
        self.assertLessEqual(poisson.sf(k_max, rate), merton.TOL)

    def check_moments(self, theta):
        m, sd, rate, jump, jsd = theta
        mean = m + rate * jump
        variance = sd**2 + rate * (jsd**2 + jump**2)
        def pdf(x):
            return np.exp(merton.logpdf(x, theta))
        for f, target in [(pdf, 1), (lambda x: x * pdf(x), mean),
                          (lambda x: (x - mean)**2 * pdf(x), variance)]:
            value, error = quad(f, -np.inf, np.inf, epsabs=1e-11, epsrel=1e-11)
            self.assertLess(error, 1e-9)
            self.assertAlmostEqual(value, target, places=9)

    def test_density_and_moments(self):
        self.check_moments(self.theta)
        self.check_moments((.001, .03, .4, -.04, .07))

    def test_four_stock_fits(self):
        dates, panel = load_panel()
        self.assertEqual(list(map(str, dates[[0, 1399, 1400, -1]])),
                         ["2020-01-03", "2025-07-30", "2025-07-31", "2026-12-18"])
        for ticker, r in panel.items():
            with self.subTest(ticker=ticker):
                train, test, u = split_returns(r)
                self.assertEqual((len(train), len(test)), (1400, 350))
                g = gbm.fit(train)
                theta, fits, profile = merton.fit(train)
                self.assertTrue(all(ok and np.isfinite(ll) for ok, ll, _ in fits + profile))
                self.assertTrue(theta[1] > 0 and theta[2] >= 0 and theta[4] > 0)
                self.check_moments(theta)
                assert_allclose(merton.logpdf(r, (*g, 0, 0, .02)), norm.logpdf(r, *g), atol=1e-12)
                for p in (gbm.tail(u, *g), merton.tail(u, theta)):
                    self.assertTrue(np.all((0 <= p) & (p <= 1)) and np.all(np.diff(p) < 0))
                # Independent, longer mixture checks truncation even on the largest observations.
                m, sd, rate, jump, jsd = theta
                k = np.arange(101)
                dist = norm(m + k * jump, np.sqrt(sd**2 + k * jsd**2))
                weights = poisson.pmf(k, rate)
                lp = merton.logpdf(r, theta)
                self.assertTrue(np.all(np.isfinite(lp)))
                assert_allclose(lp, np.log(dist.pdf(r[:, None]) @ weights), atol=1e-8, rtol=0)
                levels = [.01, .05, .95, .99]
                q = merton.quantiles(levels, theta)
                assert_allclose(dist.cdf(q[:, None]) @ weights, levels, atol=1e-9, rtol=0)

    def test_tail_probabilities_and_gbm_limit(self):
        zero = (*self.g, 0, -.1, .2)
        assert_allclose(merton.logpdf(self.returns, zero), norm.logpdf(self.returns, *self.g),
                        atol=1e-12)
        assert_allclose(merton.tail(self.u, zero), gbm.tail(self.u, *self.g))
        for p in (gbm.tail(self.u, *self.g), merton.tail(self.u, self.theta)):
            self.assertTrue(np.all((0 <= p) & (p <= 1)) and np.all(np.diff(p) < 0))
        for u in self.u:
            central, _ = quad(lambda x: np.exp(merton.logpdf(x, self.theta)), -u, u)
            self.assertAlmostEqual(merton.tail(u, self.theta), 1 - central, places=10)

    def test_likelihood_gradient(self):
        z = np.array([.02, np.log(.6), np.log(.4), -.2, np.log(1.1)])
        def evaluate(v):
            theta = (v[0], np.exp(v[1]), np.exp(v[2]), v[3], np.exp(v[4]))
            return merton.logpdf(self.train / self.g[1], theta, gradient=True)
        h = 1e-5
        approx = [(evaluate(z + d)[0].sum() - evaluate(z - d)[0].sum()) / (2 * h)
                  for d in h * np.eye(5)]
        assert_allclose(evaluate(z)[1], approx, atol=1e-6)
