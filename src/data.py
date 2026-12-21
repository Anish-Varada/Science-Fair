"""Read the frozen Yahoo Finance daily adjusted closes in trading order."""

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
STOCKS = {"TSLA": "Tesla", "NVDA": "Nvidia", "GME": "GameStop", "ED": "Consolidated Edison"}
LEVELS = np.array([0.90, 0.95, 0.99])


def load_returns():
    """Original 2020–25 Tesla study, retained as a regression check."""
    dates, prices = np.loadtxt(DATA / "TSLA.csv", delimiter=",", skiprows=1, dtype=str).T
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


def load_panel():
    """Audit the common calendar and corporate actions before differencing prices."""
    raw = np.loadtxt(DATA / "daily.csv", delimiter=",", skiprows=1, dtype=str)
    panel = {}
    baseline, old_returns = load_returns()
    sessions = np.arange("2026-01-01", "2026-12-19", dtype="datetime64[D]")
    holidays = ["2026-" + day for day in ("01-01", "01-19", "02-16", "04-03", "05-25",
                                         "06-19", "07-03", "09-07", "11-26")]
    calendar = np.r_[np.datetime64("2020-01-02"), baseline,
                     sessions[np.is_busday(sessions, holidays=holidays)]]
    for ticker in STOCKS:
        rows = raw[raw[:, 0] == ticker]
        dates = rows[:, 1].astype("datetime64[D]")
        adj, close, div, split = rows[:, 2:].astype(float).T
        if (not np.array_equal(dates, calendar) or not np.all(np.isfinite([adj, close, div, split]))
                or np.any((adj <= 0) | (close <= div) | (div < 0) | (split < 1))):
            raise ValueError(f"{ticker} has missing, unordered or invalid quotes")
        r = np.log(adj[1:] / adj[:-1])
        # Yahoo Close already reflects splits. Reconcile its dividend adjustment separately.
        check = np.log(close[1:] / (close[:-1] - div[1:]))
        if np.max(abs(r - check)) > 1e-6:
            raise ValueError(f"{ticker} adjusted-price ratios disagree with cash dividends")
        on_split = split[1:] > 1
        if np.any(abs(r[on_split]) >= np.log(split[1:][on_split]) / 2):
            raise ValueError(f"{ticker} possible split discontinuity")
        panel[ticker] = r
    np.testing.assert_allclose(panel["TSLA"][:len(baseline)], old_returns, atol=1e-12)
    return calendar[1:], panel


def split_returns(returns):
    """Adapt the previous project's training-only absolute event threshold."""
    n = int(np.floor(0.8 * len(returns)))
    train, test = returns[:n], returns[n:]
    return train, test, np.quantile(np.abs(train), LEVELS)
