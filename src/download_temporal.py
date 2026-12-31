"""Populate the private temporal price cache with yfinance, independently of the primary inputs."""
import csv
import time

import numpy as np
import yfinance as yf

from src.temporal_robustness import CORE, HISTORY, TEST, base_dates, history, panel, validated_returns


def fetch(stock, calendar):
    for attempt in range(4):
        try:
            data = yf.Ticker(stock).history(start=str(calendar[0]), end="2019-11-23",
                                            auto_adjust=False, actions=False, timeout=20)
            if data.empty:
                raise ValueError("Empty response")
            return np.asarray(data.index.date, dtype="datetime64[D]"), data["Adj Close"].to_numpy()
        except Exception as error:
            if attempt == 3:
                raise
            delay = 5 * 2**attempt
            print(f"{stock}: {error}. Retrying in {delay}s.")
            time.sleep(delay)


def save(stock, dates, prices):
    path = HISTORY / f"{stock}.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["stock", "date", "adjusted_close"])
        writer.writerows((stock, d, p) for d, p in zip(dates, prices, strict=True))
    temp.replace(path)


def main():
    yf.config.debug.hide_exceptions = False
    HISTORY.mkdir(exist_ok=True)
    yf.set_tz_cache_location(str(HISTORY / "yf_cache"))
    dates, series, _ = panel()
    calendar = np.r_[base_dates(), dates[:8]]
    pending = []
    for stock in CORE:
        try:
            history(stock, calendar, series[stock])
            print(stock, "validated cache")
        except FileNotFoundError:
            pending.append(stock)
        except (ValueError, AssertionError, KeyError) as error:
            print(stock, "invalid cache", str(error)[:160])
            pending.append(stock)
    for i, stock in enumerate(pending):
        if i and i % 3 == 0:
            time.sleep(3)
        try:
            days, prices = fetch(stock, calendar)
            missing = np.setdiff1d(calendar, days)
            if len(missing):
                print(stock, "missing sessions", len(missing), missing[0], missing[-1])
                validated_returns(stock, days, prices, calendar[TEST:], series[stock])
            else:
                validated_returns(stock, days, prices, calendar, series[stock])
            save(stock, days, prices)
            print(stock, "verified", len(days))
        except Exception as error:
            print(stock, "unverified", type(error).__name__, str(error)[:180])


if __name__ == "__main__":
    main()
