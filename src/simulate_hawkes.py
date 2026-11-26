"""Discrete-time Bernoulli Hawkes event generator."""

from __future__ import annotations

import numpy as np

from .simulation import SimulationResult, make_rng, validate_lengths


def simulate_bernoulli_hawkes(
    *,
    n_days: int = 4_000,
    burn_in: int = 1_000,
    mu: float = 0.03,
    excitation_mass: float = 0.40,
    rho: float = 0.85,
    memory: int = 60,
    seed: int | None = None,
) -> SimulationResult:
    """Generate genuine self-exciting binary events.

    The model is

        p_t = mu + a * sum(rho**(k-1) * X_(t-k), k=1,...,memory),

    The input ``excitation_mass`` is the infinite-geometric mass
    ``E_infinity = a / (1-rho)``, so ``a = excitation_mass * (1-rho)``.
    Because the implemented model retains only ``memory`` lags, its actual
    finite mass is ``E_memory = excitation_mass * (1-rho**memory)``. The
    returned probability series is the probability used before sampling each
    corresponding event.
    """

    validate_lengths(n_days, burn_in)
    if not 0.0 < mu < 1.0:
        raise ValueError("mu must lie strictly between 0 and 1.")
    if not 0.0 <= excitation_mass < 1.0:
        raise ValueError("excitation_mass must lie in [0, 1).")
    if not 0.0 < rho < 1.0:
        raise ValueError("rho must lie strictly between 0 and 1.")
    if not isinstance(memory, int) or memory <= 0:
        raise ValueError("memory must be a positive integer.")

    a = excitation_mass * (1.0 - rho)
    finite_kernel_mass = excitation_mass * (1.0 - rho**memory)
    maximum_probability = mu + finite_kernel_mass
    if maximum_probability >= 1.0:
        raise ValueError(
            "Invalid parameters: the maximum Hawkes probability must be below 1. "
            "Reduce mu or excitation_mass."
        )

    total = n_days + burn_in
    events = np.zeros(total, dtype=int)
    probabilities = np.empty(total, dtype=float)
    kernel = rho ** np.arange(memory, dtype=float)
    rng = make_rng(seed)

    for t in range(total):
        available = min(t, memory)
        if available:
            recent = events[t - available : t][::-1]
            excitation = a * float(np.dot(kernel[:available], recent))
        else:
            excitation = 0.0
        probability = mu + excitation
        if not 0.0 < probability < 1.0:
            raise RuntimeError("A valid Hawkes parameter set produced an invalid probability.")
        probabilities[t] = probability
        events[t] = int(rng.random() < probability)

    retained = slice(burn_in, None)
    expected_rate = mu / (1.0 - finite_kernel_mass)
    return SimulationResult(
        name="bernoulli_hawkes",
        events=events[retained],
        latent={"probability": probabilities[retained]},
        parameters={
            "mu": mu,
            "excitation_mass": excitation_mass,
            "infinite_kernel_mass": excitation_mass,
            "rho": rho,
            "a": a,
            "memory": memory,
            "finite_kernel_mass": finite_kernel_mass,
            "expected_event_rate": expected_rate,
            "burn_in": burn_in,
        },
    )
