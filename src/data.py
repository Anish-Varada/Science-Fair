"""Read the frozen Yahoo Finance daily adjusted closes in trading order."""

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew
from numpy.testing import assert_array_equal

DATA = Path(__file__).resolve().parents[1] / "data"
STOCKS = {"TSLA": "Tesla", "NVDA": "Nvidia", "GME": "GameStop", "ED": "Consolidated Edison"}
LEVELS = np.array([0.90, 0.95, 0.99])
ROOT = DATA.parent
# Sample specified before scoring. Codes follow the February 2025 GICS framework.
SECTORS = {
    "Information Technology": (45, "NVDA MSFT INTC"),
    "Consumer Discretionary": (25, "TSLA MCD HD"),
    "Consumer Staples": (30, "PG KO WMT"),
    "Financials": (40, "JPM GS PGR"),
    "Health Care": (35, "JNJ UNH ISRG"),
    "Energy": (10, "XOM CVX SLB"),
    "Industrials": (20, "CAT UNP DE"),
    "Materials": (15, "LIN FCX NUE"),
    "Real Estate": (60, "O AMT PLD"),
    "Utilities": (55, "ED NEE DUK"),
    "Communication Services": (50, "META VZ DIS"),
}
CORE = {s: sector for sector, (_, names) in SECTORS.items() for s in names.split()}
ROLES = {**dict.fromkeys(CORE, "core"), "GME": "stress", "SPY": "benchmark"}
GROUPS = ("Lower", "Middle", "Higher")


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
    """Use only the first 1,400 observations for the three absolute cutoffs."""
    if len(returns) != 1750:
        raise ValueError("Expected exactly 1,750 daily returns")
    n = 1400
    train, test = returns[:n], returns[n:]
    return train, test, np.quantile(np.abs(train), LEVELS)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check_data(root=ROOT):
    for entry in (root / "data/SHA256SUMS").read_text().splitlines():
        expected, name = entry.split()
        path = root / "data" / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"{name} missing or changed. See data/README.md for the frozen input requirements.")


def earlier_returns(stock, calendar, existing):
    """Join at the shared close using within-snapshot ratios, never mixed prices."""
    path = DATA / "earlier" / f"{stock}.json"
    record = json.loads(path.read_bytes())["chart"]["result"][0]
    if record["meta"]["symbol"] != stock or record["meta"]["currency"] != "USD":
        raise ValueError(f"Unexpected earlier series for {stock}")
    days = np.array([datetime.fromtimestamp(t, timezone.utc).date()
                     for t in record["timestamp"]], dtype="datetime64[D]")
    adj = np.array(record["indicators"]["adjclose"][0]["adjclose"], float)
    close = np.array(record["indicators"]["quote"][0]["close"], float)
    if not np.all(np.isfinite([adj, close])) or np.any(adj <= 0) or np.any(close <= 0):
        raise ValueError(f"Invalid earlier prices for {stock}")
    expected = np.arange("2019-11-12", "2020-01-03", dtype="datetime64[D]")
    expected = expected[np.is_busday(expected, holidays=["2019-11-28", "2019-12-25", "2020-01-01"])]
    start = np.searchsorted(days, expected[0])
    join = start + len(expected) - 1
    assert_array_equal(days[start:join+1], expected)
    assert_array_equal(days[join:].astype(str), calendar[:len(days)-join])
    changes = np.log(adj[1:]/adj[:-1])
    assert len(changes[join:]) == 8
    np.testing.assert_allclose(changes[join:], existing[:8], atol=2e-6, rtol=0, err_msg=stock)
    dividends = np.zeros(len(days))
    for event in record.get("events", {}).get("dividends", {}).values():
        date = datetime.fromtimestamp(event["date"], timezone.utc).date()
        dividends[days == np.datetime64(date)] += event["amount"]
    check = np.log(close[1:]/(close[:-1]-dividends[1:]))
    np.testing.assert_allclose(changes[start:join], check[start:join], atol=2e-6, rtol=0, err_msg=stock)
    return expected[1:], changes[start:join]


def panel():
    """Check raw files, session dates, corporate actions and adjusted price ratios."""
    check_data()
    dates, original = load_panel()
    calendar = np.r_[np.datetime64("2020-01-02"), dates].astype(str)
    hashes = {Path(name).stem: sha for sha, name in
              (line.split() for line in (ROOT/"data/robustness.sha256").read_text().splitlines())}
    if set(hashes) != set(ROLES)-original.keys():
        raise ValueError("Snapshot list differs from the frozen sample")
    with (ROOT/"data/daily.csv").open() as f:
        old = list(csv.DictReader(f))

    def day(timestamp):
        return datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()

    returns, audit = {}, []
    for stock in ROLES:
        if stock in original:
            rows = [r for r in old if r["ticker"] == stock]
            days = [r["date"] for r in rows]
            adj, close, dividends, splits = np.array([[float(r[k]) for r in rows] for k in
                ("adjusted_close_usd", "split_adjusted_close_usd", "cash_dividend_usd", "split_factor")])
        else:
            path = ROOT/f"data/robustness/{stock}.json"
            if not path.is_file() or digest(path) != hashes[stock]:
                raise ValueError(f"Missing or changed {stock} input. See data/README.md")
            data = json.loads(path.read_bytes())["chart"]["result"][0]
            meta = data["meta"]
            if (meta["symbol"], meta["currency"], meta["instrumentType"]) != (
                    stock, "USD", "ETF" if stock == "SPY" else "EQUITY"):
                raise ValueError(f"Unexpected provider metadata for {stock}")
            days = list(map(day, data["timestamp"]))
            adj = np.array(data["indicators"]["adjclose"][0]["adjclose"], float)
            close = np.array(data["indicators"]["quote"][0]["close"], float)
            dividends, splits = np.zeros(len(days)), np.ones(len(days))
            for action in data.get("events", {}).get("dividends", {}).values():
                ex_date = day(action["date"])
                if days[0] <= ex_date <= days[-1]:
                    dividends[days.index(ex_date)] += action["amount"]
            for action in data.get("events", {}).get("splits", {}).values():
                splits[days.index(day(action["date"]))] *= action["numerator"]/action["denominator"]
        assert_array_equal(days, calendar, err_msg=stock)
        if (not np.isfinite([adj, close, dividends, splits]).all() or np.any(adj <= 0)
                or np.any(dividends < 0) or np.any(splits <= 0) or np.any(close <= dividends)):
            raise ValueError(f"Invalid prices or actions for {stock}")
        r = np.log(adj[1:]/adj[:-1])
        residual = abs(r-np.log(close[1:]/(close[:-1]-dividends[1:])))
        # Small distribution factors such as Realty Income's spin-off need separate review.
        large_split = abs(np.log(splits[1:])) > .1
        if residual.max() > 1e-6 or np.any(abs(r[large_split]) >= .5*abs(np.log(splits[1:][large_split]))):
            raise ValueError(f"Inspect corporate actions for {stock}")
        if stock in original:
            assert_array_equal(r, original[stock])
        returns[stock] = r
        audit.append(dict(stock=stock, closes=len(adj), dividends=int(sum(dividends > 0)),
                          action_factors=" | ".join(f"{d} {f:g}" for d, f in zip(days, splits) if f != 1),
                          max_adjustment_error=residual.max(),
                          abs_log_move_ge_20pct=" | ".join(dates[abs(r) >= .20].astype(str))))
    # Audit the complete snapshot, then restrict the analysis to the chosen endpoint.
    end = np.searchsorted(dates, np.datetime64("2026-10-30"), side="right")
    entries = (DATA / "earlier.sha256").read_text().splitlines()
    if {entry.split()[1] for entry in entries} != {f"data/earlier/{s}.json" for s in ROLES}:
        raise ValueError("Unexpected earlier snapshot list")
    for entry in entries:
        sha, name = entry.split()
        if digest(ROOT / name) != sha:
            raise ValueError(f"Changed historical input {name}")
    for stock, x in returns.items():
        early_dates, early = earlier_returns(stock, calendar, x)
        returns[stock] = np.r_[early, x[:end]]
    return np.r_[early_dates, dates[:end]], returns, audit


def classify(training):
    """Receive training arrays only. The reference assets cannot shift either boundary."""
    sd = {s: x.std(ddof=1) for s, x in training.items()}
    cuts = np.quantile([sd[s] for s in CORE], [1/3, 2/3])
    rows = []
    for s, x in training.items():
        sector = CORE.get(s, "")
        row = dict(stock=s, role=ROLES[s], gics=SECTORS[sector][0] if sector else "",
                   sector=sector, volatility=GROUPS[np.searchsorted(cuts, sd[s])],
                   training_n=len(x), daily_sd_pct=100*sd[s], annual_sd_pct=100*np.sqrt(252)*sd[s],
                   skew=skew(x, bias=False), excess_kurtosis=kurtosis(x, bias=False),
                   max_abs_pct=100*max(abs(x)))
        for q, u in zip((90, 95, 99), np.quantile(abs(x), LEVELS)):
            row[f"u{q}_pct"] = 100*u
            row[f"above_{q}"] = int(sum(abs(x) > u))
        rows.append(row)
    return rows, cuts
