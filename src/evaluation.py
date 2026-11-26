"""Statistical evaluation functions for the final Hawkes experiment."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.stats import fisher_exact

from .fit_hawkes import HawkesFit, probabilities_from_fit


def monte_carlo_p_value(observed: float, null_statistics: Iterable[float]) -> float:
    """Exact-rank Monte Carlo p-value with the standard +1 correction."""

    null = np.asarray(list(null_statistics), dtype=float)
    if null.ndim != 1 or len(null) == 0 or not np.all(np.isfinite(null)):
        raise ValueError("null_statistics must be a nonempty finite 1-D collection.")
    if not np.isfinite(observed):
        raise ValueError("observed must be finite.")
    return float((1 + np.count_nonzero(null >= observed)) / (len(null) + 1))


def monte_carlo_cutoff(null_statistics: Iterable[float], alpha: float = 0.05) -> float:
    """Return the order-statistic cutoff corresponding to the exact rank rule.

    Detection should still be calculated from ``monte_carlo_p_value`` so ties
    are handled conservatively. This cutoff is primarily for plots.
    """

    null = np.sort(np.asarray(list(null_statistics), dtype=float))
    if null.ndim != 1 or len(null) == 0 or not np.all(np.isfinite(null)):
        raise ValueError("null_statistics must be a nonempty finite 1-D collection.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one.")
    # For B=999 and alpha=.05 this selects T^0_(950), using one-based indexing.
    index = int(np.ceil((1.0 - alpha) * (len(null) + 1))) - 1
    index = min(max(index, 0), len(null) - 1)
    return float(null[index])


def brier_score(probabilities: Iterable[float], events: Iterable[int]) -> float:
    """Mean squared error for probability forecasts."""

    probabilities_array = np.asarray(list(probabilities), dtype=float)
    events_array = np.asarray(list(events), dtype=int)
    if probabilities_array.shape != events_array.shape or probabilities_array.ndim != 1:
        raise ValueError("probabilities and events must be same-length 1-D arrays.")
    if len(events_array) == 0:
        raise ValueError("Forecast arrays may not be empty.")
    if np.any((probabilities_array < 0.0) | (probabilities_array > 1.0)):
        raise ValueError("Forecast probabilities must lie in [0, 1].")
    if not np.all(np.isin(events_array, (0, 1))):
        raise ValueError("Forecast events may contain only zero and one.")
    return float(np.mean((probabilities_array - events_array) ** 2))


def forecast_scores(
    events: np.ndarray,
    fit: HawkesFit,
    train_size: int,
) -> tuple[float, float, float]:
    """Return Hawkes Brier score, baseline score, and relative Brier skill."""

    if not 1 <= train_size < len(events):
        raise ValueError("train_size must leave nonempty training and test periods.")
    probabilities = probabilities_from_fit(events, fit)
    test_events = events[train_size:]
    hawkes_score = brier_score(probabilities[train_size:], test_events)
    baseline_probability = float(np.mean(events[:train_size]))
    baseline_score = brier_score(
        np.full(len(test_events), baseline_probability), test_events
    )
    skill = float(1.0 - hawkes_score / baseline_score) if baseline_score > 0 else float("nan")
    return hawkes_score, baseline_score, skill


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""

    if not isinstance(successes, int) or not isinstance(total, int):
        raise TypeError("successes and total must be integers.")
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Require 0 <= successes <= total and total > 0.")
    p = successes / total
    denominator = 1.0 + z**2 / total
    center = (p + z**2 / (2.0 * total)) / denominator
    halfwidth = z / denominator * np.sqrt(
        p * (1.0 - p) / total + z**2 / (4.0 * total**2)
    )
    return float(center - halfwidth), float(center + halfwidth)


def risk_difference_interval(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int,
) -> tuple[float, float, float]:
    """Newcombe-Wilson interval for the difference p_a - p_b."""

    p_a = successes_a / total_a
    p_b = successes_b / total_b
    lower_a, upper_a = wilson_interval(successes_a, total_a)
    lower_b, upper_b = wilson_interval(successes_b, total_b)
    difference = p_a - p_b
    lower = difference - np.sqrt((p_a - lower_a) ** 2 + (upper_b - p_b) ** 2)
    upper = difference + np.sqrt((upper_a - p_a) ** 2 + (p_b - lower_b) ** 2)
    return float(difference), float(lower), float(upper)


def fisher_detection_p_value(
    detected_a: int,
    total_a: int,
    detected_b: int,
    total_b: int,
) -> float:
    """Two-sided Fisher exact p-value comparing two detection rates."""

    table = [
        [detected_a, total_a - detected_a],
        [detected_b, total_b - detected_b],
    ]
    return float(fisher_exact(table, alternative="two-sided").pvalue)


def holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Holm-adjust a prespecified family of p-values."""

    values = np.asarray(list(p_values), dtype=float)
    if values.ndim != 1 or len(values) == 0 or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("p_values must be a nonempty 1-D collection in [0, 1].")
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running_max = 0.0
    m = len(values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted


def bootstrap_mean_interval(
    values: Iterable[float],
    *,
    seed: int,
    replicates: int = 5_000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean across independent sequences."""

    sample = np.asarray(list(values), dtype=float)
    sample = sample[np.isfinite(sample)]
    if len(sample) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(sample), size=(replicates, len(sample)))
    means = np.mean(sample[indices], axis=1)
    return tuple(float(x) for x in np.quantile(means, [alpha / 2, 1 - alpha / 2]))

