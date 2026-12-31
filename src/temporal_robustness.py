"""Run the original split and two earlier splits without writing to the primary study.

Optional inputs: data/temporal/{ticker}.csv from the yfinance downloader or
Yahoo chart JSON with adjusted closes from 2017-02-01 through 2019-11-22.
"""
import csv
import json
from datetime import datetime, timezone

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src import gbm, merton
from src.data import digest, CORE, DATA, ROOT, panel, split_returns
from src.decomposition import advantage
from src.evaluation import fitted, read
from src.magnitude import SIZES, intervals, magnitude_codes, size_masks
from src.validation import BLOCKS, block_indices
from src.visualization import plt

OUT = ROOT / "output/temporal"
HISTORY = DATA / "temporal"
TRAIN, TEST = 1400, 350
PERIODS = ("Earlier 1", "Earlier 2", "Primary")
# NYSE full closures, including the December 5, 2018 national day of mourning.
CLOSED = """
2017-02-20 2017-04-14 2017-05-29 2017-07-04 2017-09-04 2017-11-23 2017-12-25
2018-01-01 2018-01-15 2018-02-19 2018-03-30 2018-05-28 2018-07-04 2018-09-03
2018-11-22 2018-12-05 2018-12-25 2019-01-01 2019-01-21 2019-02-18 2019-04-19
2019-05-27 2019-07-04 2019-09-02
""".split()


def history(stock, calendar, existing):
    """Check the calendar and join on within-source returns, never on price levels."""
    cache = HISTORY / f"{stock}.csv"
    if cache.is_file():
        with cache.open() as file:
            rows = list(csv.DictReader(file))
        if any(r["stock"] != stock for r in rows):
            raise ValueError(f"Wrong ticker in {cache}")
        dates = np.array([r["date"] for r in rows], dtype="datetime64[D]")
        prices = np.array([r["adjusted_close"] for r in rows], float)
    else:
        dates, prices = chart_prices(stock)
    return validated_returns(stock, dates, prices, calendar, existing)


def chart_prices(stock):
    path = HISTORY / f"{stock}.json"
    record = json.loads(path.read_bytes())["chart"]["result"][0]
    meta = record["meta"]
    if (meta["symbol"], meta["currency"], meta["instrumentType"]) != (stock, "USD", "EQUITY"):
        raise ValueError(f"Unexpected metadata for {stock}")
    dates = np.array([datetime.fromtimestamp(t, timezone.utc).date()
                      for t in record["timestamp"]], dtype="datetime64[D]")
    prices = np.asarray(record["indicators"]["adjclose"][0]["adjclose"], float)
    return dates, prices


def validated_returns(stock, dates, prices, calendar, existing):
    if np.any(np.diff(dates) <= np.timedelta64(0, "D")):
        raise ValueError(f"Duplicate or unordered dates for {stock}")
    if len(prices) != len(dates) or not np.all(np.isfinite(prices) & (prices > 0)):
        raise ValueError(f"Missing or invalid closes for {stock}")
    start = np.searchsorted(dates, calendar[0])
    stop = start + len(calendar)
    assert_array_equal(dates[start:stop], calendar, err_msg=stock)
    changes = np.log(prices[start+1:stop]/prices[start:stop-1])
    assert_allclose(changes[-8:], existing[:8], atol=2e-6, rtol=0, err_msg=stock)
    return changes[:-8]


def score(period, dates, series, draws):
    """Estimate each stock separately, then resample common dates across stocks."""
    samples = {s: split_returns(series[s]) for s in CORE}
    primary = period == "Primary"
    saved = fitted({s: x[0] for s, x in samples.items()}) if primary else {}
    gains, labels = [], []
    for stock, (train, test, _) in samples.items():
        if primary:
            g, m = saved[stock][:2]
        else:
            g = gbm.fit(train)
            m, _, _ = merton.fit(train)
        gains.append(advantage(test, g, m))
        labels.append(magnitude_codes(train, test))
    gains = np.stack(gains)
    masks = dict(zip(SIZES, size_masks(np.stack(labels)), strict=True))
    assert_array_equal(sum(masks.values()), np.ones_like(gains))
    daily = {"overall": gains.mean(axis=0)}
    daily.update({name: (mask * gains).mean(axis=0) for name, mask in masks.items()})
    assert_allclose(sum(daily[k] for k in SIZES), daily["overall"], atol=1e-12, rtol=0)
    for row in intervals(daily, draws, masks):
        name = row["band"]
        yield dict(period=period, train_start=dates[0], train_end=dates[TRAIN-1],
                   test_start=dates[TRAIN], test_end=dates[-1],
                   count=int(masks[name].sum()) if name in masks else gains.size,
                   total_llr=daily[name].sum()*len(CORE), **row)


def verify_primary(rows):
    references = {(r["band"], r["block_days"]): r for r in read("supplementary/magnitude_intervals")}
    for r in read("supplementary/block_intervals"):
        if r["group"] == "Core by stock":
            references["overall", r["block_days"]] = dict(daily=r["total"], low=r["total_lo"],
                                                         high=r["total_hi"])
    for row in rows:
        ref = references[row["band"], str(row["block_days"])]
        for field in ("daily", "low", "high"):
            assert_allclose(row[field], float(ref[field]), atol=1e-12, rtol=0)


def chart(rows):
    """Show only observed periods, with the same five-day intervals as Figure 3."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    names = ("overall", *SIZES)
    groups = {r["period"] for r in rows}
    width = .72 / len(groups)
    for j, period in enumerate(p for p in PERIODS if p in groups):
        values = {r["band"]: r for r in rows if r["period"] == period and r["block_days"] == 5}
        y, low, high = (np.array([values[k][field] for k in names]) for field in ("daily", "low", "high"))
        x = np.arange(len(names)) + (j - (len(groups)-1)/2)*width
        label = f"{values['overall']['test_start']} to {values['overall']['test_end']}"
        ax.bar(x, y, width, yerr=[y-low, high-y], capsize=3, label=label)
    ax.axhline(0, color="black")
    ax.set_xticks(range(len(names)), [k.title() for k in names])
    ax.set_ylabel("Contribution to overall gain per stock-day")
    ax.set_title("Log-score gain by test period (Merton minus GBM)")
    ax.set_xlabel("Return magnitude (95% block intervals)")
    if len(groups) == 1:
        ax.set_title("Primary period only (Merton minus GBM)")
    else:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "temporal.png", dpi=360)
    plt.close(fig)


def comparison(rows, full_dates):
    lines = [
        "# Temporal robustness",
        "",
        "Each window uses 1,400 training returns and 350 test returns per stock. "
        "Dates refer to the closing day of each return. The three tests are disjoint.",
        "",
        "| Period | Training | Testing | Overall | Small | Intermediate | Large | Extreme |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    outcomes = []
    for i, period in enumerate(PERIODS):
        start = i*TEST
        a, b, c, d = full_dates[[start, start+TRAIN-1, start+TRAIN, start+TRAIN+TEST-1]]
        values = {r["band"]: r["daily"] for r in rows if r["period"] == period and r["block_days"] == 5}
        cells = [period, f"{a} – {b}", f"{c} – {d}"]
        if values:
            cells.extend(f"{values[k]:+.4f}" for k in ("overall", *SIZES))
            largest = values["small"] > max(0, *(values[k] for k in SIZES[1:]))
            outcomes.append((period, largest))
        else:
            cells.extend(["Unavailable"] + ["—"]*4)
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "Values are Merton minus GBM log scores per stock-day. The four contributions sum to "
        "the overall score before rounding. The CSV includes pointwise 95% intervals from "
        "2,000 synchronized block draws for each of 5, 10 and 20 trading days.",
        "",
        "Adjacent training windows share 1,050 dates. The first and last share 700. "
        "Each earlier test is part of later training data. Each fit and percentile calculation "
        "uses only returns before its own test. The sample uses the original 33 stocks retrospectively.",
        "",
    ])
    for period, largest in outcomes:
        result = "had" if largest else "did not have"
        lines.append(f"- {period} — Small returns {result} the largest positive contribution.")
    if len(outcomes) < len(PERIODS):
        lines.append("\nThe full comparison requires additional validated adjusted closes for all 33 stocks.")
    else:
        lines.append(f"\nSmall returns led in {sum(v for _, v in outcomes)} of 3 periods.")
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n")


def base_dates():
    days = np.arange("2017-02-01", "2019-11-13", dtype="datetime64[D]")
    base = days[np.is_busday(days, holidays=CLOSED)]
    assert len(base) == 2*TEST+1
    return base


def main():
    dates, series, _ = panel()
    for line in (DATA / "temporal.sha256").read_text().splitlines():
        expected, path = line.split()
        if (ROOT / path).exists() and digest(ROOT / path) != expected:
            raise ValueError(f"Changed historical snapshot: {path}")
    base = base_dates()
    assert len(dates) == TRAIN+TEST
    full_dates = np.r_[base[1:], dates]
    available = {}
    for i, period in enumerate(PERIODS[:2]):
        calendar = np.r_[base[i*TEST:], dates[:8]]
        extra = {}
        for stock in CORE:
            try:
                extra[stock] = history(stock, calendar, series[stock])
            except (OSError, ValueError, KeyError, TypeError, IndexError, AssertionError) as error:
                print(period, stock, error)
        print(f"{period} valid histories: {len(extra)}/{len(CORE)}.")
        if len(extra) == len(CORE):
            available[period] = extra
    draws = {b: block_indices(TEST, b) for b in BLOCKS}
    rows = list(score("Primary", dates, series, draws))
    verify_primary(rows)
    for i, period in enumerate(PERIODS[:2]):
        if period in available:
            window = slice(i*TEST, i*TEST+TRAIN+TEST)
            combined = {s: np.r_[available[period][s], series[s]][:TRAIN+TEST] for s in CORE}
            rows.extend(score(period, full_dates[window], combined, draws))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    chart(rows)
    comparison(rows, full_dates)


if __name__ == "__main__":
    main()
