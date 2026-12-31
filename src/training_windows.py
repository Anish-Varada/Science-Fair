"""Compare nested training windows on the same test dates. Run with python -m src.training_windows."""

import csv

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

from src import gbm, merton
from src.data import CORE, ROOT, SECTORS, panel
from src.evaluation import fitted, read
from src.magnitude import SIZES, magnitude_codes

TEST = 350
PRIMARY = 1400


def compare(dates, series, length):
    """Score each stock once and aggregate its daily scores by sector and size."""
    stop = len(dates) - TEST
    start = stop - length
    training = {s: series[s][start:stop] for s in CORE}
    saved = fitted(training) if length == PRIMARY else {}
    scores, codes = [], []
    for stock, train in training.items():
        test = series[stock][stop:]
        if stock in saved:
            g, t = saved[stock][:2]
        else:
            g = gbm.fit(train)
            t, _, _ = merton.fit(train)
        scores.append(np.stack([norm.logpdf(test, *g), merton.logpdf(test, t)]))
        codes.append(magnitude_codes(train, test))
    scores = np.stack(scores)
    codes = np.stack(codes)
    assert_array_equal(scores.shape, (len(CORE), 2, TEST))
    groups = {"All": list(CORE), **{k: names.split() for k, (_, names) in SECTORS.items()}}
    for group, members in groups.items():
        ix = [list(CORE).index(s) for s in members]
        values = scores[ix]
        for k, band in enumerate(("overall", *SIZES), -1):
            mask = codes[ix] == k if k >= 0 else np.ones_like(codes[ix], dtype=bool)
            count = int(mask.sum())
            ll = (values * mask[:, None, :]).sum(axis=2)
            gain = ll[:, 1] - ll[:, 0]
            total = gain.sum()
            yield dict(window="primary" if length == PRIMARY else "alternative",
                       training_days=length, training_start=dates[start], training_end=dates[stop-1],
                       test_days=TEST, test_start=dates[stop], test_end=dates[-1],
                       group=group, band=band, stocks=len(ix), returns=count,
                       gbm_log_likelihood=ll[:, 0].sum(), merton_log_likelihood=ll[:, 1].sum(),
                       total_llr=total, mean_llr=total/count if count else "",
                       contribution_per_stock_day=total/(len(ix)*TEST),
                       stocks_positive=int((gain > 0).sum()))


def main():
    dates, series, _ = panel()
    rows = []
    for length in (1000, PRIMARY, 1800):
        if length + TEST > len(dates):
            print(f"Skipped {length}/{TEST}. Need {length+TEST} returns, have {len(dates)}.")
            continue
        rows.extend(compare(dates, series, length))
    if not rows:
        return
    for row in rows:
        if row["band"] != "overall":
            continue
        subset = [r for r in rows if r["training_days"] == row["training_days"]
                  and r["group"] == row["group"] and r["band"] != "overall"]
        for key in ("returns", "gbm_log_likelihood", "merton_log_likelihood", "total_llr"):
            assert_allclose(sum(r[key] for r in subset), row[key], atol=1e-9, rtol=0)
    baseline = [r for r in read("tables/model_performance") if r["stock"] in CORE]
    primary = next(r for r in rows if r["window"] == "primary" and r["group"] == "All")
    assert_allclose(primary["total_llr"], sum(float(r["total_gain"]) for r in baseline), atol=1e-9)
    for key, field in (("gbm_log_likelihood", "gbm_nll"), ("merton_log_likelihood", "merton_nll")):
        assert_allclose(primary[key], -TEST*sum(float(r[field]) for r in baseline), atol=1e-9)
    for band in read("tables/magnitude"):
        if band["group"] == "All":
            result = next(r for r in rows if r["window"] == "primary" and r["group"] == "All"
                          and r["band"] == band["band"])
            assert result["returns"] == int(band["count"])
            assert_allclose(result["total_llr"], float(band["gain"]), atol=1e-9, rtol=0)
    with (ROOT / "results/training_windows.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["group"] == "All":
            print(row["training_days"], row["band"], row["returns"], row["mean_llr"],
                  row["total_llr"], row["stocks_positive"])


if __name__ == "__main__":
    main()
