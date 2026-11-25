"""Two-state hidden Markov return generator."""

from __future__ import annotations

import numpy as np

from .simulation import SimulationResult, make_rng, validate_lengths


def simulate_two_state_hmm(
    *,
    n_days: int = 4_000,
    burn_in: int = 1_000,
    calm_to_storm: float = 0.01,
    storm_to_calm: float = 0.10,
    calm_standard_deviation: float = 1.0,
    storm_standard_deviation: float = 4.0,
    seed: int | None = None,
) -> SimulationResult:
    """Generate calm/storm Gaussian returns with persistent hidden states."""

    validate_lengths(n_days, burn_in)
    for name, probability in (
        ("calm_to_storm", calm_to_storm),
        ("storm_to_calm", storm_to_calm),
    ):
        if not 0.0 < probability < 1.0:
            raise ValueError(f"{name} must lie strictly between 0 and 1.")
    if not np.isfinite(calm_standard_deviation) or calm_standard_deviation <= 0:
        raise ValueError("calm_standard_deviation must be positive and finite.")
    if (
        not np.isfinite(storm_standard_deviation)
        or storm_standard_deviation <= calm_standard_deviation
    ):
        raise ValueError(
            "storm_standard_deviation must be finite and greater than the calm value."
        )

    transition = np.array(
        [
            [1.0 - calm_to_storm, calm_to_storm],
            [storm_to_calm, 1.0 - storm_to_calm],
        ]
    )
    storm_probability = calm_to_storm / (calm_to_storm + storm_to_calm)

    total = n_days + burn_in
    rng = make_rng(seed)
    states = np.empty(total, dtype=int)
    states[0] = int(rng.random() < storm_probability)
    for t in range(1, total):
        states[t] = int(rng.random() >= transition[states[t - 1], 0])

    daily_standard_deviation = np.where(
        states == 0, calm_standard_deviation, storm_standard_deviation
    )
    innovations = rng.standard_normal(total)
    returns = daily_standard_deviation * innovations

    retained = slice(burn_in, None)
    return SimulationResult(
        name="two_state_hmm",
        returns=returns[retained],
        latent={
            "state": states[retained],
            "conditional_standard_deviation": daily_standard_deviation[retained],
            "innovation": innovations[retained],
        },
        parameters={
            "calm_to_storm": calm_to_storm,
            "storm_to_calm": storm_to_calm,
            "calm_standard_deviation": calm_standard_deviation,
            "storm_standard_deviation": storm_standard_deviation,
            "stationary_storm_probability": storm_probability,
            "mean_storm_duration": 1.0 / storm_to_calm,
            "burn_in": burn_in,
        },
    )
