"""Reproduce the four-stock comparison without regenerating earlier outputs."""

import csv

import numpy as np

from main import ROOT, analyze, write_table
from src.data import LEVELS, STOCKS, load_panel, split_returns
from src.figures import BLUE, GRID, INK, RUST, STYLE, page, plt, save


def tesla_reference(test, cutoffs):
    """Use the saved 2026 Tesla benchmark and check it against the common split."""
    with (ROOT / "results/summary.csv").open(newline="") as file:
        row = next(r for r in csv.DictReader(file) if r["ticker"] == "TSLA")
        scores = [float(row[key]) for key in ("test_nll_gbm", "test_nll_merton")]
    with (ROOT / "results/tails.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["ticker"] == "TSLA"]
    np.testing.assert_allclose([float(r["level"]) for r in rows], LEVELS)
    np.testing.assert_allclose([float(r["train_cutoff"]) for r in rows], cutoffs)
    rates = np.array([[float(r[key]) for r in rows]
                      for key in ("test_rate", "gbm_prob", "merton_prob")])
    np.testing.assert_allclose(rates[0], (abs(test[:, None]) > cutoffs).mean(axis=0))
    return scores, rates


@plt.rc_context(STYLE)
def figure5(predictions):
    fig = page("Out-of-Sample Extreme-Return Predictions Across Four Stocks", 6.6)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.105, right=.97, bottom=.165, top=.785, wspace=.21, hspace=.46)
    x = np.arange(len(LEVELS))
    for ax, (ticker, rates) in zip(axes.flat, predictions.items()):
        ax.set_title(f"{STOCKS[ticker]}  ({ticker})", loc="left", fontsize=11.5, pad=8)
        ax.set_xticks(x, [f"{q * 100:.0f}th" for q in LEVELS])
        # Keep a zero baseline and leave space for the unusually large GBM estimate for GME.
        step = 10 if ticker == "GME" else 5
        ax.set_yticks(np.arange(4) * step)
        ax.set(xlim=(-.5, len(x) - .5), ylim=(0, 3.5 * step))
        ax.tick_params(axis="x", length=0, pad=6)
        ax.grid(axis="y", color=GRID, lw=.5)
        for offset, name, color, values in zip((-1, 0, 1), ("Observed", "GBM", "Merton"),
                                                (INK, BLUE, RUST), rates * 100):
            bars = ax.bar(x + offset * .29, values, width=.235, color=color, label=name)
            labels = ["<0.01" if 0 < v < .01 else f"{v:.2f}" for v in values]
            ax.bar_label(bars, labels, padding=3, color=color, fontsize=8.5)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center",
               bbox_to_anchor=(.5, .86), ncol=3, handlelength=1.3)
    fig.text(.027, .48, "Exceedance probability (%)", rotation=90, va="center", fontsize=11.5)
    fig.text(.54, .092, "Percentile of absolute daily log returns in training", ha="center")
    save(fig, ROOT / "figures/05_extreme_predictions.png", 5,
         "Observed rates use 350 test days per stock. GameStop has a wider vertical scale.")


def main():
    dates, panel = load_panel()
    performance, extremes, predictions = [], [], {}
    for ticker, returns in panel.items():
        if ticker == "TSLA":
            train, test, cutoffs = split_returns(returns)
            scores, rates = tesla_reference(test, cutoffs)
        else:
            *_, plot = analyze(ticker, dates, returns)
            train, cutoffs = plot["train"], plot["cutoffs"]
            test = returns[len(train):]
            scores, rates = plot["scores"], plot["rates"]
        predictions[ticker] = rates
        performance.append([ticker, len(train), len(test), *scores])
        for q, u, probabilities in zip(LEVELS, cutoffs, rates.T):
            count = np.count_nonzero(abs(test) > u)
            extremes.append([ticker, f"{q:.0%}", f"{u:.4%}",
                             *(f"{p:.4%}" for p in probabilities), count])

    write_table("phase2_performance.csv", ["Stock", "Training observations", "Testing observations",
                                           "GBM NLL", "Merton NLL"], performance)
    write_table("phase2_extremes.csv", ["Stock", "Percentile", "Cutoff", "Actual", "GBM",
                                        "Merton", "Observed exceedances"], extremes)
    figure5(predictions)


if __name__ == "__main__":
    main()
