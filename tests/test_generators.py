"""Automated checks for the five synthetic-data generators."""

from __future__ import annotations

import unittest

import numpy as np

from src import (
    simulate_bernoulli_hawkes,
    simulate_fractional_volatility,
    simulate_garch11,
    simulate_independent_normal_returns,
    simulate_two_state_hmm,
    threshold_absolute_returns,
)
from src.simulate_fractional_volatility import fractional_gaussian_noise


class GeneratorTests(unittest.TestCase):
    def test_fixed_seeds_are_reproducible(self) -> None:
        functions = (
            simulate_independent_normal_returns,
            simulate_bernoulli_hawkes,
            simulate_garch11,
            simulate_fractional_volatility,
            simulate_two_state_hmm,
        )
        for function in functions:
            first = function(n_days=300, burn_in=100, seed=123)
            second = function(n_days=300, burn_in=100, seed=123)
            first_values = first.returns if first.returns is not None else first.events
            second_values = second.returns if second.returns is not None else second.events
            np.testing.assert_array_equal(first_values, second_values)

    def test_all_generators_return_requested_length(self) -> None:
        results = (
            simulate_independent_normal_returns(n_days=250, seed=1),
            simulate_bernoulli_hawkes(n_days=250, seed=2),
            simulate_garch11(n_days=250, seed=3),
            simulate_fractional_volatility(n_days=250, seed=4),
            simulate_two_state_hmm(n_days=250, seed=5),
        )
        self.assertTrue(all(result.n_days == 250 for result in results))

    def test_hawkes_events_and_probabilities_are_valid(self) -> None:
        result = simulate_bernoulli_hawkes(n_days=1_000, seed=7)
        self.assertTrue(np.all(np.isin(result.events, (0, 1))))
        probabilities = result.latent["probability"]
        self.assertTrue(np.all((probabilities >= 0.0) & (probabilities <= 1.0)))
        self.assertAlmostEqual(result.parameters["a"], 0.06)

    def test_invalid_hawkes_probability_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            simulate_bernoulli_hawkes(mu=0.30, excitation_mass=0.80)

    def test_hawkes_reports_infinite_and_finite_mass_separately(self) -> None:
        result = simulate_bernoulli_hawkes(n_days=100, seed=17)
        self.assertEqual(result.parameters["infinite_kernel_mass"], 0.40)
        expected_finite = 0.40 * (1.0 - 0.85**60)
        self.assertAlmostEqual(result.parameters["finite_kernel_mass"], expected_finite)

    def test_garch_variance_is_positive(self) -> None:
        result = simulate_garch11(n_days=2_000, seed=8)
        self.assertTrue(np.all(result.latent["conditional_variance"] > 0.0))
        self.assertAlmostEqual(result.parameters["unconditional_variance"], 1.0)

    def test_fractional_noise_has_expected_positive_lag_one_dependence(self) -> None:
        rng = np.random.default_rng(9)
        noise = fractional_gaussian_noise(20_000, hurst=0.80, rng=rng)
        observed = float(np.corrcoef(noise[:-1], noise[1:])[0, 1])
        expected = 0.5 * (2.0 ** (2.0 * 0.80) - 2.0)
        self.assertAlmostEqual(observed, expected, delta=0.08)

    def test_hmm_states_are_binary(self) -> None:
        result = simulate_two_state_hmm(n_days=2_000, seed=10)
        self.assertTrue(np.all(np.isin(result.latent["state"], (0, 1))))
        self.assertAlmostEqual(result.parameters["stationary_storm_probability"], 1 / 11)

    def test_threshold_uses_training_data_only(self) -> None:
        original = np.linspace(-2.0, 2.0, 100)
        changed_test = original.copy()
        changed_test[75:] = 1_000.0
        first = threshold_absolute_returns(original)
        second = threshold_absolute_returns(changed_test)
        self.assertEqual(first.threshold, second.threshold)
        np.testing.assert_array_equal(first.train_events, second.train_events)


if __name__ == "__main__":
    unittest.main()
