"""Checks for the frozen generator parameter configuration."""

from __future__ import annotations

import unittest

from src.experiment_config import FROZEN_CONFIG, load_parameter_config


class ExperimentConfigTests(unittest.TestCase):
    def test_frozen_configuration_passed_calibration(self) -> None:
        config = load_parameter_config(FROZEN_CONFIG)
        self.assertEqual(config["status"], "frozen_after_calibration")
        self.assertTrue(config["calibration"]["all_prespecified_rules_passed"])
        self.assertLessEqual(config["calibration"]["largest_relative_difference"], 0.10)

    def test_frozen_garch_is_stationary(self) -> None:
        config = load_parameter_config(FROZEN_CONFIG)
        parameters = config["generators"]["GARCH(1,1)"]
        self.assertLess(parameters["alpha"] + parameters["beta"], 1.0)
        self.assertAlmostEqual(
            parameters["omega"], 1.0 - parameters["alpha"] - parameters["beta"]
        )


if __name__ == "__main__":
    unittest.main()
