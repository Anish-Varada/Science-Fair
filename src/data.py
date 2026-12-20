"""Read the frozen Yahoo Finance daily adjusted closes in trading order."""

from pathlib import Path

import numpy as np

PRICES = Path(__file__).resolve().parents[1] / "data" / "TSLA.csv"
LEVELS = np.array([0.90, 0.95, 0.99])


def load_returns():
    dates, prices = np.loadtxt(PRICES, delimiter=",", skiprows=1, dtype=str).T
    dates = dates.astype("datetime64[D]")
    prices = prices.astype(float)
    # Reject gaps instead of turning a missing session into a multi-day return.
    years = dates.astype("datetime64[Y]")
    counts = np.unique(years, return_counts=True)[1]
    if (dates[0] != np.datetime64("2020-01-02") or dates[-1] != np.datetime64("2025-12-31")
            or not np.array_equal(counts, [253, 252, 251, 250, 252, 250])
            or not np.all(np.diff(dates).astype(int) > 0) or not np.all(np.is_busday(dates))
            or not np.all(np.isfinite(prices) & (prices > 0))):
        raise ValueError("Check the TSLA snapshot for missing, invalid or unordered quotes.")
    return dates[1:], np.log(prices[1:] / prices[:-1])


def split_returns(returns):
    """Adapt the previous project's training-only absolute event threshold."""
    n = int(np.floor(0.8 * len(returns)))
    train, test = returns[:n], returns[n:]
    return train, test, np.quantile(np.abs(train), LEVELS)
