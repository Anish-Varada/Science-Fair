"""Convert simulated returns into daily extreme-event indicators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EventConversion:
    events: NDArray[np.int_]
    threshold: float
    train_size: int
    quantile: float

    @property
    def train_events(self) -> NDArray[np.int_]:
        return self.events[: self.train_size]

    @property
    def test_events(self) -> NDArray[np.int_]:
        return self.events[self.train_size :]


def threshold_absolute_returns(
    returns: NDArray[np.float64],
    *,
    train_fraction: float = 0.75,
    quantile: float = 0.95,
) -> EventConversion:
    """Create 0/1 events using a threshold learned from training data only.

    The unchanged training threshold is applied to the held-out test period.
    This prevents future returns from leaking into model training.
    """

    values = np.asarray(returns, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("returns must be a 1-D array with at least two values.")
    if not np.all(np.isfinite(values)):
        raise ValueError("returns contains a non-finite value.")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must lie strictly between 0 and 1.")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must lie strictly between 0 and 1.")

    train_size = int(np.floor(len(values) * train_fraction))
    if train_size == 0 or train_size == len(values):
        raise ValueError("The requested split leaves an empty train or test period.")

    threshold = float(np.quantile(np.abs(values[:train_size]), quantile))
    events = (np.abs(values) > threshold).astype(int)
    return EventConversion(events, threshold, train_size, quantile)
