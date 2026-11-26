"""Checks for the final experiment's statistical calculations."""

from __future__ import annotations

import unittest

import numpy as np

from src.evaluation import (
    brier_score,
    holm_adjust,
    monte_carlo_cutoff,
    monte_carlo_p_value,
    risk_difference_interval,
    wilson_interval,
)
from src.experiment_design import GENERATORS, assert_unique_seeds, experiment_seed


class EvaluationTests(unittest.TestCase):
    def test_monte_carlo_p_value_uses_plus_one_and_counts_ties(self) -> None:
        null = np.array([0.1, 0.2, 0.3, 0.3])
        self.assertAlmostEqual(monte_carlo_p_value(0.3, null), 3 / 5)
        self.assertAlmostEqual(monte_carlo_p_value(0.4, null), 1 / 5)

    def test_999_null_cutoff_is_950th_order_statistic(self) -> None:
        null = np.arange(1, 1000, dtype=float)
        self.assertEqual(monte_carlo_cutoff(null), 950.0)

    def test_brier_score_matches_hand_calculation(self) -> None:
        probabilities = [0.1, 0.8]
        events = [0, 1]
        self.assertAlmostEqual(brier_score(probabilities, events), (0.01 + 0.04) / 2)

    def test_wilson_interval_contains_observed_proportion(self) -> None:
        lower, upper = wilson_interval(82, 100)
        self.assertLess(lower, 0.82)
        self.assertGreater(upper, 0.82)

    def test_risk_difference_interval_contains_point_estimate(self) -> None:
        difference, lower, upper = risk_difference_interval(80, 100, 5, 100)
        self.assertAlmostEqual(difference, 0.75)
        self.assertLess(lower, difference)
        self.assertGreater(upper, difference)

    def test_holm_adjustment_is_monotone_in_sorted_order(self) -> None:
        raw = np.array([0.04, 0.001, 0.02])
        adjusted = holm_adjust(raw)
        order = np.argsort(raw)
        self.assertTrue(np.all(np.diff(adjusted[order]) >= 0.0))
        self.assertTrue(np.all(adjusted >= raw))

    def test_phase_and_generator_seeds_do_not_overlap(self) -> None:
        seeds = [
            experiment_seed(phase, generator_index, replicate)
            for phase in ("pilot", "null", "evaluation")
            for generator_index in range(len(GENERATORS))
            for replicate in range(100)
        ]
        assert_unique_seeds(seeds)
        self.assertEqual(len(seeds), len(set(seeds)))


if __name__ == "__main__":
    unittest.main()
