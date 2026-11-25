"""Memoryless Gaussian log-return generator (the Brownian control)."""

from __future__ import annotations

import numpy as np

from .simulation import SimulationResult, make_rng, validate_lengths


def simulate_independent_normal_returns(
    *,
    n_days: int = 4_000,
    burn_in: int = 1_000,
    mean: float = 0.0,
    standard_deviation: float = 1.0,
    seed: int | None = None,
) -> SimulationResult:
    """Generate independent normal daily log returns.

    A burn-in is included only to keep the interface identical across all five
    generators; independence means it is not mathematically necessary here.
    """

    validate_lengths(n_days, burn_in)
    if not np.isfinite(mean):
        raise ValueError("mean must be finite.")
    if not np.isfinite(standard_deviation) or standard_deviation <= 0.0:
        raise ValueError("standard_deviation must be positive and finite.")

    rng = make_rng(seed)
    all_returns = rng.normal(mean, standard_deviation, n_days + burn_in)
    returns = all_returns[burn_in:].astype(float, copy=False)

    return SimulationResult(
        name="independent_normal",
        returns=returns,
        parameters={
            "mean": mean,
            "standard_deviation": standard_deviation,
            "burn_in": burn_in,
        },
    )
