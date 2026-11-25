"""Fano-factor measurements for binary event sequences."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


DEFAULT_WINDOWS = (5, 10, 20, 40, 80)


def fano_factor(
    events: NDArray[np.int_],
    window: int,
    *,
    ddof: int = 1,
) -> float:
    """Calculate Var(window count) / Mean(window count).

    The sequence is divided into non-overlapping windows. Any incomplete final
    window is omitted. Sample variance (``ddof=1``) is the default.
    """

    values = np.asarray(events)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("events must be a nonempty 1-D array.")
    if not np.all(np.isin(values, (0, 1))):
        raise ValueError("events may contain only 0 and 1.")
    if not isinstance(window, int) or window <= 0:
        raise ValueError("window must be a positive integer.")
    if ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1.")

    complete_windows = len(values) // window
    if complete_windows <= ddof:
        raise ValueError("Not enough complete windows for the requested variance.")
    counts = values[: complete_windows * window].reshape(complete_windows, window).sum(1)
    mean_count = float(np.mean(counts))
    if mean_count == 0.0:
        return float("nan")
    return float(np.var(counts, ddof=ddof) / mean_count)


def fano_curve(
    events: NDArray[np.int_],
    windows: Iterable[int] = DEFAULT_WINDOWS,
) -> dict[int, float]:
    """Return Fano factors at each requested time scale."""

    return {window: fano_factor(events, window) for window in windows}
