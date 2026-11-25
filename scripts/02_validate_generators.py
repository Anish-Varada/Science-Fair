#!/usr/bin/env python3
"""Run one reproducible example of every generator and print basic checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import (  # noqa: E402
    simulate_bernoulli_hawkes,
    simulate_fractional_volatility,
    simulate_garch11,
    simulate_independent_normal_returns,
    simulate_two_state_hmm,
    threshold_absolute_returns,
)


def lag_one_correlation(values: np.ndarray) -> float:
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


def fano_factor(events: np.ndarray, window: int = 20) -> float:
    complete = len(events) // window
    counts = events[: complete * window].reshape(complete, window).sum(axis=1)
    mean = float(np.mean(counts))
    return float(np.var(counts, ddof=1) / mean) if mean > 0.0 else float("nan")


def summarize_returns(name: str, returns: np.ndarray) -> None:
    converted = threshold_absolute_returns(returns)
    train_rate = float(np.mean(converted.train_events))
    test_rate = float(np.mean(converted.test_events))
    abs_return_acf = lag_one_correlation(np.abs(returns))
    fano20 = fano_factor(converted.events)
    print(
        f"{name:23s} n={len(returns):4d}  "
        f"train rate={train_rate:6.3f}  test rate={test_rate:6.3f}  "
        f"ACF1(|r|)={abs_return_acf:6.3f}  F(20)={fano20:6.3f}"
    )


def main() -> None:
    independent = simulate_independent_normal_returns(seed=101)
    hawkes = simulate_bernoulli_hawkes(seed=102)
    garch = simulate_garch11(seed=103)
    fractional = simulate_fractional_volatility(seed=104)
    hmm = simulate_two_state_hmm(seed=105)

    print("Generator validation using planned starting parameters\n")
    summarize_returns(independent.name, independent.returns)
    print(
        f"{hawkes.name:23s} n={hawkes.n_days:4d}  "
        f"event rate={np.mean(hawkes.events):6.3f}  "
        f"mean p={np.mean(hawkes.latent['probability']):6.3f}  "
        f"F(20)={fano_factor(hawkes.events):6.3f}"
    )
    summarize_returns(garch.name, garch.returns)
    summarize_returns(fractional.name, fractional.returns)
    summarize_returns(hmm.name, hmm.returns)

    print("\nHidden-process checks")
    print(
        "GARCH variance: "
        f"min={np.min(garch.latent['conditional_variance']):.4f}, "
        f"mean={np.mean(garch.latent['conditional_variance']):.4f}"
    )
    print(
        "Fractional noise lag-1 correlation: "
        f"{lag_one_correlation(fractional.latent['fractional_noise']):.3f}"
    )
    print(
        "HMM observed storm fraction: "
        f"{np.mean(hmm.latent['state']):.3f} "
        f"(theory {hmm.parameters['stationary_storm_probability']:.3f})"
    )


if __name__ == "__main__":
    main()
