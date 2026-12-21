"""Fit on the first 80% of each stock's returns, then score the frozen models."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, norm

from src import gbm, merton
from src.data import LEVELS, load_panel, split_returns
from src.figures import make_figures

ROOT = Path(__file__).resolve().parent
PARAMS = ["m", "sigma", "lambda", "mu_J", "sigma_J"]


def write_table(name, header, rows):
    with (ROOT / "results" / name).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def analyze(ticker, dates, returns):
    train, test, u = split_returns(returns)
    g = gbm.fit(train)
    theta, fits, profile = merton.fit(train)
    runs = [(ticker, label, i, ok, ll, *params)
            for label, trials in [("free", fits), ("fixed_lambda", profile)]
            for i, (ok, ll, params) in enumerate(trials, 1)]
    counts = (abs(test[:, None]) > u).sum(axis=0)
    rates = np.array([counts / len(test), gbm.tail(u, *g), merton.tail(u, theta)])
    test_g, test_m = norm.logpdf(test, *g), merton.logpdf(test, theta)
    scores = np.array([[-norm.logpdf(train, *g).mean(), -merton.logpdf(train, theta).mean()],
                       [-test_g.mean(), -test_m.mean()]])
    if not np.isfinite(scores).all() or not np.all((rates >= 0) & (rates <= 1)):
        raise ValueError(f"Invalid scores or probabilities for {ticker}")
    gain = scores[1, 0] - scores[1, 1]
    k_train, k_test = (kurtosis(r, fisher=True, bias=False) for r in (train, test))
    converged = sum(ok for ok, _, _ in fits)
    summary = [ticker, *g, *theta, *scores.ravel(), gain, k_train, k_test, test.std(), converged]
    levels = [.01, .05, .95, .99]
    obs = np.quantile(test, levels)
    q_g, q_m = norm.ppf(levels, *g), merton.quantiles(levels, theta)
    quantiles = [(ticker, *row) for row in zip(levels, obs, q_g, q_m, q_g - obs, q_m - obs)]
    diff = test_m - test_g
    above = np.array([diff[abs(test) > cutoff].sum() for cutoff in u])
    tails = [(ticker, *row) for row in zip(LEVELS, u, counts, *rates, above, diff.sum() - above)]
    print(f"{ticker}  {converged}/{len(fits)} converged   test ΔNLL {gain:+.6f}")
    if ticker == "GME":
        # Sensitivity to the noncash warrant distribution absent from Yahoo's dividend field.
        keep = dates[len(train):] != np.datetime64("2025-10-03")
        print(f"  Excluding Oct 3, 2025 from scoring only, ΔNLL {diff[keep].mean():+.6f}")
    plot = dict(train=train, g=g, theta=theta, cutoffs=u, rates=rates, scores=scores[1],
                gain=gain, kurtosis=k_train, returns=returns)
    return summary, runs, tails, quantiles, plot


def main():
    for folder in ("results", "figures"):
        (ROOT / folder).mkdir(exist_ok=True)
    dates, panel = load_panel()
    summaries, runs, tails, quantiles, plots = [], [], [], [], {}
    for ticker, returns in panel.items():
        row, trials, probabilities, signed, plots[ticker] = analyze(ticker, dates, returns)
        summaries.append(row)
        runs.extend(trials)
        tails.extend(probabilities)
        quantiles.extend(signed)
    n = len(plots["TSLA"]["train"])
    print(f"Train {dates[0]} to {dates[n-1]} ({n}), test {dates[n]} to {dates[-1]} ({len(dates)-n})")
    write_table("summary.csv", ["ticker", "gbm_m", "gbm_sigma", *["merton_" + p for p in PARAMS],
                                "train_nll_gbm", "train_nll_merton", "test_nll_gbm", "test_nll_merton",
                                "delta_nll", "train_excess_kurtosis", "test_excess_kurtosis",
                                "test_sd", "converged_starts"], summaries)
    write_table("optimization.csv", ["ticker", "search", "run", "converged", "train_log_likelihood",
                                     *PARAMS], runs)
    write_table("tails.csv", ["ticker", "level", "train_cutoff", "test_count", "test_rate",
                              "gbm_prob", "merton_prob", "test_log_gain_above",
                              "test_log_gain_at_or_below"], tails)
    write_table("quantiles.csv", ["ticker", "level", "test_q", "gbm_q", "merton_q",
                                  "gbm_minus_test", "merton_minus_test"], quantiles)
    make_figures(ROOT / "figures", dates, plots)


if __name__ == "__main__":
    main()
