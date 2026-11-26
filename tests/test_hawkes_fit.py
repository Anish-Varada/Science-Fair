"""Mathematical and numerical checks for Bernoulli Hawkes fitting."""

from __future__ import annotations

import unittest

import numpy as np

from src.fit_hawkes import (
    a_from_finite_mass,
    bernoulli_log_likelihood,
    finite_excitation_mass,
    fit_bernoulli_hawkes,
    hawkes_probabilities,
)
from src.simulate_hawkes import simulate_bernoulli_hawkes


class HawkesFitTests(unittest.TestCase):
    def test_finite_mass_round_trip(self) -> None:
        mass = 0.40
        rho = 0.85
        a = a_from_finite_mass(mass, rho, 60)
        self.assertAlmostEqual(finite_excitation_mass(a, rho, 60), mass, places=12)

    def test_probabilities_match_hand_calculation(self) -> None:
        events = np.array([0, 1, 0, 1], dtype=int)
        probabilities = hawkes_probabilities(
            events, mu=0.05, a=0.10, rho=0.50, memory=3
        )
        expected = np.array([0.05, 0.05, 0.15, 0.10])
        np.testing.assert_allclose(probabilities, expected)

    def test_log_likelihood_matches_hand_calculation(self) -> None:
        events = np.array([0, 1, 0], dtype=int)
        probabilities = np.array([0.10, 0.20, 0.30])
        expected = np.log(0.90) + np.log(0.20) + np.log(0.70)
        self.assertAlmostEqual(
            bernoulli_log_likelihood(events, probabilities), expected
        )

    def test_fit_produces_valid_parameters(self) -> None:
        simulation = simulate_bernoulli_hawkes(n_days=3_000, seed=991)
        fit = fit_bernoulli_hawkes(simulation.events)
        self.assertTrue(fit.converged)
        self.assertGreater(fit.mu, 0.0)
        self.assertGreaterEqual(fit.excitation_mass, 0.0)
        self.assertLess(fit.mu + fit.excitation_mass, 1.0)
        self.assertTrue(0.0 < fit.rho < 1.0)

    def test_known_hawkes_mass_is_recovered_in_long_sequence(self) -> None:
        simulation = simulate_bernoulli_hawkes(n_days=30_000, seed=992)
        fit = fit_bernoulli_hawkes(simulation.events)
        true_mass = float(simulation.parameters["finite_kernel_mass"])
        self.assertAlmostEqual(fit.excitation_mass, true_mass, delta=0.10)

    def test_exact_zero_excitation_boundary_is_available(self) -> None:
        # Alternating events have no positive self-exciting pattern. The exact
        # constant-Bernoulli boundary must be part of the fitted parameter space.
        events = np.tile(np.array([0, 1], dtype=int), 500)
        fit = fit_bernoulli_hawkes(events)
        self.assertTrue(fit.zero_excitation_boundary)
        self.assertEqual(fit.excitation_mass, 0.0)
        self.assertEqual(fit.a, 0.0)
        self.assertFalse(fit.rho_identified)


if __name__ == "__main__":
    unittest.main()
