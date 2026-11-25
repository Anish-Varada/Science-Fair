"""GARCH(1,1) return generator."""

from __future__ import annotations

import numpy as np

from .simulation import SimulationResult, make_rng, validate_lengths


def simulate_garch11(
    *,
    n_days: int = 4_000,
    burn_in: int = 1_000,
    alpha: float = 0.10,
    beta: float = 0.88,
    omega: float | None = None,
    seed: int | None = None,
) -> SimulationResult:
    """Generate stationary Gaussian-innovation GARCH(1,1) returns.

    When ``omega`` is omitted, it is set to ``1-alpha-beta``, giving the
    process an unconditional variance of one.
    """

    validate_lengths(n_days, burn_in)
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be nonnegative and finite.")
    if not np.isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be nonnegative and finite.")
    if alpha + beta >= 1.0:
        raise ValueError("Stationarity requires alpha + beta < 1.")

    if omega is None:
        omega = 1.0 - alpha - beta
    if not np.isfinite(omega) or omega <= 0.0:
        raise ValueError("omega must be positive and finite.")

    total = n_days + burn_in
    rng = make_rng(seed)
    innovations = rng.standard_normal(total)
    variances = np.empty(total, dtype=float)
    returns = np.empty(total, dtype=float)

    variances[0] = omega / (1.0 - alpha - beta)
    returns[0] = np.sqrt(variances[0]) * innovations[0]
    for t in range(1, total):
        variances[t] = (
            omega + alpha * returns[t - 1] ** 2 + beta * variances[t - 1]
        )
        returns[t] = np.sqrt(variances[t]) * innovations[t]

    retained = slice(burn_in, None)
    return SimulationResult(
        name="garch_1_1",
        returns=returns[retained],
        latent={
            "conditional_variance": variances[retained],
            "innovation": innovations[retained],
        },
        parameters={
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "persistence": alpha + beta,
            "unconditional_variance": omega / (1.0 - alpha - beta),
            "burn_in": burn_in,
        },
    )
