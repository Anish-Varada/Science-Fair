"""Maximum-likelihood fitting for the discrete Bernoulli Hawkes model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, minimize
from scipy.special import expit


PROBABILITY_EPSILON = 1e-9


@dataclass(frozen=True)
class HawkesFit:
    """Estimated parameters and numerical diagnostics from one fit."""

    mu: float
    a: float
    rho: float
    excitation_mass: float
    log_likelihood: float
    converged: bool
    message: str
    iterations: int
    successful_starts: int
    attempted_starts: int
    memory: int
    training_event_rate: float
    zero_excitation_boundary: bool
    rho_identified: bool
    rho_lower_bound: float
    rho_upper_bound: float


def finite_excitation_mass(a: float, rho: float, memory: int) -> float:
    """Total kernel weight actually present in a finite-memory model."""

    if a < 0.0:
        raise ValueError("a must be nonnegative.")
    if not 0.0 < rho < 1.0:
        raise ValueError("rho must lie strictly between 0 and 1.")
    if not isinstance(memory, int) or memory <= 0:
        raise ValueError("memory must be a positive integer.")
    return float(a * (1.0 - rho**memory) / (1.0 - rho))


def a_from_finite_mass(mass: float, rho: float, memory: int) -> float:
    """Convert a finite kernel mass into its first-lag coefficient ``a``."""

    if mass < 0.0:
        raise ValueError("mass must be nonnegative.")
    if not 0.0 < rho < 1.0:
        raise ValueError("rho must lie strictly between 0 and 1.")
    if not isinstance(memory, int) or memory <= 0:
        raise ValueError("memory must be a positive integer.")
    return float(mass * (1.0 - rho) / (1.0 - rho**memory))


def _validate_events(events: NDArray[np.int_]) -> NDArray[np.float64]:
    values = np.asarray(events)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("events must be a 1-D array with at least two observations.")
    if not np.all(np.isin(values, (0, 1))):
        raise ValueError("events may contain only 0 and 1.")
    return values.astype(float, copy=False)


def excitation_history(
    events: NDArray[np.int_],
    *,
    rho: float,
    memory: int = 60,
) -> NDArray[np.float64]:
    """Calculate the geometrically weighted event history before every day."""

    values = _validate_events(events)
    if not 0.0 < rho < 1.0:
        raise ValueError("rho must lie strictly between 0 and 1.")
    if not isinstance(memory, int) or memory <= 0:
        raise ValueError("memory must be a positive integer.")

    kernel = rho ** np.arange(memory, dtype=float)
    convolution = np.convolve(values, kernel, mode="full")
    history = np.zeros(len(values), dtype=float)
    history[1:] = convolution[: len(values) - 1]
    return history


def hawkes_probabilities(
    events: NDArray[np.int_],
    *,
    mu: float,
    a: float,
    rho: float,
    memory: int = 60,
) -> NDArray[np.float64]:
    """Return each day's probability based only on earlier observed events."""

    if not 0.0 < mu < 1.0:
        raise ValueError("mu must lie strictly between 0 and 1.")
    mass = finite_excitation_mass(a, rho, memory)
    if mu + mass >= 1.0:
        raise ValueError("mu plus finite excitation mass must be less than 1.")
    history = excitation_history(events, rho=rho, memory=memory)
    probabilities = mu + a * history
    if np.any(probabilities <= 0.0) or np.any(probabilities >= 1.0):
        raise ValueError("The supplied parameters produce an invalid probability.")
    return probabilities


def bernoulli_log_likelihood(
    events: NDArray[np.int_],
    probabilities: NDArray[np.float64],
) -> float:
    """Bernoulli log-likelihood for an observed event sequence."""

    values = _validate_events(events)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != values.shape:
        raise ValueError("events and probabilities must have the same shape.")
    if np.any(probabilities <= 0.0) or np.any(probabilities >= 1.0):
        raise ValueError("probabilities must lie strictly between 0 and 1.")
    return float(
        np.sum(values * np.log(probabilities) + (1.0 - values) * np.log1p(-probabilities))
    )


def _logit(probability: float) -> float:
    clipped = float(np.clip(probability, 1e-8, 1.0 - 1e-8))
    return float(np.log(clipped / (1.0 - clipped)))


def _unpack_parameters(
    transformed: NDArray[np.float64],
    *,
    memory: int,
    rho_lower_bound: float,
    rho_upper_bound: float,
    epsilon: float = PROBABILITY_EPSILON,
) -> tuple[float, float, float, float]:
    """Map unconstrained optimizer values to valid Hawkes parameters.

    The transformation guarantees ``mu > 0``, ``mass >= 0``, and
    ``mu + mass < 1``. Consequently every possible event history produces a
    valid Bernoulli probability.
    """

    mu = epsilon + (1.0 - 2.0 * epsilon) * float(expit(transformed[0]))
    available_mass = 1.0 - epsilon - mu
    mass = available_mass * float(expit(transformed[1]))
    rho = rho_lower_bound + (rho_upper_bound - rho_lower_bound) * float(
        expit(transformed[2])
    )
    a = a_from_finite_mass(mass, rho, memory)
    return mu, a, rho, mass


def _starting_points(
    event_rate: float,
    *,
    rho_lower_bound: float,
    rho_upper_bound: float,
) -> list[NDArray[np.float64]]:
    guesses = (
        (0.0001, 0.20),
        (0.03, 0.50),
        (0.12, 0.70),
        (0.30, 0.85),
        (0.55, 0.94),
        (0.80, 0.98),
    )
    starts: list[NDArray[np.float64]] = []
    for mass, rho in guesses:
        mu = float(np.clip(event_rate * (1.0 - mass), 1e-4, 0.25))
        mu_fraction = mu / (1.0 - 2.0 * PROBABILITY_EPSILON)
        capacity = 1.0 - PROBABILITY_EPSILON - mu
        mass_fraction = mass / capacity
        bounded_rho = float(np.clip(rho, rho_lower_bound, rho_upper_bound))
        rho_fraction = (bounded_rho - rho_lower_bound) / (
            rho_upper_bound - rho_lower_bound
        )
        starts.append(
            np.array(
                [
                    _logit(mu_fraction),
                    _logit(mass_fraction),
                    _logit(rho_fraction),
                ]
            )
        )
    return starts


def fit_bernoulli_hawkes(
    events: NDArray[np.int_],
    *,
    memory: int = 60,
    max_iterations: int = 750,
    rho_lower_bound: float = 0.001,
    rho_upper_bound: float = 0.999,
) -> HawkesFit:
    """Fit the finite-memory Bernoulli Hawkes model by maximum likelihood.

    Six deterministic starting points reduce the risk of accepting a poor
    local optimum. If at least one optimization converges, the best converged
    result is used; otherwise the best finite result is returned and explicitly
    marked as not converged.
    """

    values = _validate_events(events)
    if not isinstance(memory, int) or memory <= 0:
        raise ValueError("memory must be a positive integer.")
    if not isinstance(max_iterations, int) or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer.")
    if not 0.0 < rho_lower_bound < rho_upper_bound < 1.0:
        raise ValueError("rho bounds must satisfy 0 < lower < upper < 1.")
    event_rate = float(np.mean(values))
    if event_rate == 0.0 or event_rate == 1.0:
        raise ValueError("The training sequence must contain both events and non-events.")

    def objective(transformed: NDArray[np.float64]) -> float:
        mu, a, rho, _ = _unpack_parameters(
            transformed,
            memory=memory,
            rho_lower_bound=rho_lower_bound,
            rho_upper_bound=rho_upper_bound,
        )
        history = excitation_history(values, rho=rho, memory=memory)
        probabilities = mu + a * history
        probabilities = np.clip(
            probabilities, PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON
        )
        return -bernoulli_log_likelihood(values, probabilities)

    results: list[OptimizeResult] = []
    for start in _starting_points(
        event_rate,
        rho_lower_bound=rho_lower_bound,
        rho_upper_bound=rho_upper_bound,
    ):
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            options={"maxiter": max_iterations, "ftol": 1e-11, "gtol": 1e-7},
        )
        if np.isfinite(result.fun):
            results.append(result)

    if not results:
        raise RuntimeError("Every Hawkes optimization attempt returned a non-finite result.")
    successful = [result for result in results if result.success]
    candidates = successful if successful else results
    best = min(candidates, key=lambda result: float(result.fun))
    mu, a, rho, mass = _unpack_parameters(
        best.x,
        memory=memory,
        rho_lower_bound=rho_lower_bound,
        rho_upper_bound=rho_upper_bound,
    )

    # The transformed positive-mass parameterization cannot attain the exact
    # boundary mass=0. Include the constant Bernoulli boundary explicitly so
    # the returned fit is a genuine constrained maximum over that boundary too.
    constant_mu = event_rate
    constant_probabilities = np.full(len(values), constant_mu, dtype=float)
    constant_log_likelihood = bernoulli_log_likelihood(values, constant_probabilities)
    positive_log_likelihood = -float(best.fun)
    zero_excitation_boundary = constant_log_likelihood >= positive_log_likelihood
    if zero_excitation_boundary:
        mu = constant_mu
        mass = 0.0
        a = 0.0
        # rho is unidentified when mass=0. Store a harmless conventional value
        # for prediction, and expose rho_identified=False to prevent interpretation.
        rho = 0.5
        selected_log_likelihood = constant_log_likelihood
    else:
        selected_log_likelihood = positive_log_likelihood

    return HawkesFit(
        mu=mu,
        a=a,
        rho=rho,
        excitation_mass=mass,
        log_likelihood=selected_log_likelihood,
        converged=bool(best.success),
        message=str(best.message),
        iterations=int(best.nit),
        successful_starts=len(successful),
        attempted_starts=len(results),
        memory=memory,
        training_event_rate=event_rate,
        zero_excitation_boundary=zero_excitation_boundary,
        rho_identified=not zero_excitation_boundary,
        rho_lower_bound=rho_lower_bound,
        rho_upper_bound=rho_upper_bound,
    )


def probabilities_from_fit(
    events: NDArray[np.int_], fit: HawkesFit
) -> NDArray[np.float64]:
    """Apply fitted parameters to an event sequence without refitting."""

    return hawkes_probabilities(
        events,
        mu=fit.mu,
        a=fit.a,
        rho=fit.rho,
        memory=fit.memory,
    )
