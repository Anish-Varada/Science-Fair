"""Fit on the first 80% of TSLA returns, then score the frozen models."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from src import gbm, merton
from src.data import LEVELS, load_returns, split_returns
from src.tsla_figures import make_figures
from main import ROOT, PARAMS, write_table


def main():
    for folder in ("results", "figures"):
        (ROOT / folder / "tsla_2025").mkdir(parents=True, exist_ok=True)
    dates, returns = load_returns()
    train, test, u = split_returns(returns)
    g = gbm.fit(train)
    theta, fits, profile = merton.fit(train)
    print(f"Training {len(train)} days through {dates[len(train)-1]}, test {len(test)} from {dates[len(train)]}")
    print(f"Merton converged from {sum(ok for ok, _, _ in fits)}/{len(fits)} starts.")
    print(f"95th percentile of absolute training returns = {u[1]:.6%}")

    write_table("tsla_2025/optimization.csv", ["search", "converged", "train_log_likelihood", *PARAMS],
                [(label, ok, ll, *params) for label, runs in [("free", fits), ("fixed_lambda", profile)]
                 for ok, ll, params in runs])
    models = [("GBM", (*g, 0, "", ""), lambda x: norm.logpdf(x, *g)),
              ("Merton", theta, lambda x: merton.logpdf(x, theta))]
    scores = []
    for name, params, logpdf in models:
        scores.append([name, *params, -logpdf(train).mean(), -logpdf(test).mean()])
        print(f"{name} test mean NLL = {scores[-1][-1]:.6f}")
    write_table("tsla_2025/parameters.csv", ["model", *PARAMS, "train_mean_nll", "test_mean_nll"], scores)

    counts = np.array([(abs(r[:, None]) > u).sum(axis=0) for r in (train, test)])
    tails = [lambda v: gbm.tail(v, *g), lambda v: merton.tail(v, theta)]
    rates = [counts[0] / len(train), counts[1] / len(test), *(tail(u) for tail in tails)]
    observed = np.quantile(abs(test), LEVELS)
    predicted = np.array([[brentq(lambda v: tail(v) - (1 - q), 0, 1)
                           for q in LEVELS] for tail in tails])
    # Decompose the total test log-score difference without refitting either model.
    gain = merton.logpdf(test, theta) - norm.logpdf(test, *g)
    above = np.array([gain[abs(test) > cutoff].sum() for cutoff in u])
    write_table("tsla_2025/tails.csv", ["level", "train_cutoff", "train_count", "test_count",
                              "train_rate", "test_rate", "gbm_prob", "merton_prob",
                              "test_abs_q", "gbm_abs_q", "merton_abs_q",
                              "gbm_q_minus_test", "merton_q_minus_test",
                              "test_log_gain_above", "test_log_gain_at_or_below"],
                zip(LEVELS, u, *counts, *rates, observed, *predicted, *(predicted - observed),
                    above, gain.sum() - above))
    make_figures(ROOT / "figures" / "tsla_2025", dates, returns, len(train), u, g, theta, rates)


if __name__ == "__main__":
    main()
