"""Journal figures for multi-stock log returns. All plotted returns use percent units."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, MaxNLocator, NullLocator
import numpy as np
from scipy.stats import norm

from . import gbm, merton
from .data import STOCKS

INK, BLUE, RUST = "#202529", "#244f72", "#983e25"
GRAY, GRID = "#626a70", "#dce0e2"
STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
    "axes.linewidth": .65, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.labelpad": 5, "legend.frameon": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "xtick.major.width": .6, "ytick.major.width": .6, "legend.fontsize": 10,
}


def page(title, height=4.5):
    fig = plt.figure(figsize=(8.2, height))
    fig.text(.055, .92, title, fontsize=15)
    return fig


def save(fig, path, number, caption):
    fig.text(.055, .048, f"Figure {number}.", fontsize=10, weight="bold")
    fig.text(.139, .048, caption, fontsize=10)
    fig.savefig(path, dpi=360, metadata={"Description": caption})
    plt.close(fig)


def density(ax, train, g, theta, limit, width):
    # Normalize over the full sample before zooming in on the center.
    extent = np.ceil(max(abs(train)) * 100 / width) + 1
    bins = (np.arange(-extent, extent + 1) - .5) * width
    grid = np.linspace(-limit, limit, 1201)
    ax.grid(axis="y", color=GRID, lw=.45)
    ax.hist(100 * train, bins=bins, density=True, color="#d8dde0", edgecolor="#858e94",
            linewidth=.4, label="Training returns")
    ax.plot(grid, norm.pdf(grid / 100, *g) / 100, color=BLUE, lw=1.55, ls="--", label="GBM")
    ax.plot(grid, np.exp(merton.logpdf(grid / 100, theta)) / 100,
            color=RUST, lw=1.55, label="Merton")
    ax.set_xlim(-limit, limit)
    ax.set_xticks(np.linspace(-limit, limit, 5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    outside = np.sum(abs(train) * 100 > limit)
    ax.text(.98, .94, f"{outside} outside view", ha="right", va="top", fontsize=9,
            transform=ax.transAxes, color=GRAY)


def distributions(folder, plots):
    fig = page("Daily log-return distributions in the training sample", 6.5)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.12, right=.965, bottom=.17, top=.79, hspace=.44, wspace=.26)
    for ax, (ticker, p), (limit, width) in zip(axes.flat, plots.items(),
                                                [(16, 1), (12, .75), (24, 1.5), (6, .25)]):
        ax.set_title(f"{STOCKS[ticker]}  ({ticker})", loc="left", fontsize=11, pad=7)
        density(ax, p["train"], p["g"], p["theta"], limit, width)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .86), ncol=3)
    fig.text(.028, .48, "Density per percentage point", rotation=90, va="center")
    fig.text(.54, .098, "Daily log return (%)", ha="center")
    save(fig, folder / "01_distributions.png", 1,
         "Axes vary by stock. Histograms use all 1,400 training days, including observations outside the view.")


def absolute_tails(folder, plots):
    fig = page("Absolute-return tails in the training sample", 7.1)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.12, right=.96, bottom=.165, top=.835, hspace=.38, wspace=.28)
    # Different horizontal ranges keep the tail visible at each stock's return scale.
    limits = {"TSLA": 18, "NVDA": 15, "GME": 60, "ED": 10}
    for letter, ax, (ticker, p) in zip("abcd", axes.flat, plots.items()):
        limit = limits[ticker]
        values = np.sort(abs(p["train"]))
        # Evaluate P(|r| > u) exactly at each distinct observed magnitude.
        knots = np.unique(np.r_[0, values[values < limit / 100], limit / 100])
        counts = len(values) - np.searchsorted(values, knots, side="right")
        ax.step(100 * knots, 100 * counts / len(values), where="post", color=INK,
                lw=1, label="Training data")
        u = np.linspace(0, limit / 100, 801)
        ax.plot(100 * u, 100 * gbm.tail(u, *p["g"]), "--", color=BLUE, lw=1.55, label="GBM")
        ax.plot(100 * u, 100 * merton.tail(u, p["theta"]), color=RUST, lw=1.55, label="Merton")
        ax.set_title(f"({letter})  {STOCKS[ticker]}  ({ticker})", loc="left", fontsize=11.5, pad=8)
        ax.set(yscale="log", xlim=(0, limit), ylim=(.001, 115))
        ax.set_xticks(np.linspace(0, limit, 7 if limit in (18, 60) else 6))
        ax.set_yticks([.001, .01, .1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color=GRID, lw=.5)
        ax.legend(loc="lower left", fontsize=9, borderaxespad=.35, handlelength=2.2)
    fig.text(.028, .5, "Exceedance probability (%)", rotation=90, va="center", fontsize=11.5)
    fig.text(.54, .097, "Absolute log-return cutoff (%)", ha="center", fontsize=11.5)
    save(fig, folder / "S2_absolute_tails.png", "S2",
         "Each tick down divides the probability by ten. Horizontal scales vary by stock.")


def exceedances(folder, plots):
    fig = page("Test frequencies and model probabilities by cutoff", 7.6)
    styles = [("Observed", "o", INK), ("GBM", "s", BLUE), ("Merton", "D", RUST)]
    for i, (q, xmax) in enumerate(zip([90, 95, 99], [28, 11, 1.8])):
        ax = fig.add_axes([.245, .65 - .247 * i, .405, .15])
        y = np.arange(3, -1, -1)
        ax.set(xlim=(-xmax * .025, xmax), ylim=(-.53, 3.53))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", lw=.5, color=GRID)
        ax.text(-.46, 1.13, f"{q}th percentile", fontsize=11, transform=ax.transAxes)
        for j, (label, marker, color) in enumerate(styles):
            x = 1.21 + j * .225
            ax.text(x, 1.13, label, color=color, ha="right", transform=ax.transAxes, fontsize=10)
            values = np.array([100 * p["rates"][j, i] for p in plots.values()])
            ax.plot(values, y + (.27 - j * .27), ls="none", marker=marker, ms=4.1,
                    color=color, label=label)
            for v, pos in zip(values, y):
                value = "<0.01%" if 0 < v < .01 else f"{v:.2f}%"
                ax.text(x, pos, value, va="center", ha="right", color=color,
                        transform=ax.get_yaxis_transform(), fontsize=10)
        for pos, (ticker, p) in zip(y, plots.items()):
            ax.text(-.46, pos, ticker, transform=ax.get_yaxis_transform(), va="center", fontsize=10)
            ax.text(-.06, pos, f'{p["cutoffs"][i]:.2%}', transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=10)
        if i == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .871),
                       ncol=3, handlelength=1)
    fig.text(.447, .093, "Exceedance probability (%)", ha="center")
    save(fig, folder / "02_exceedances.png", 2,
         "Left values are absolute return cutoffs. Black dots show test frequencies. Scales differ by percentile.")


def scores(folder, plots):
    fig = page("Held-out negative log-likelihood by stock")
    ax = fig.add_axes([.14, .225, .53, .53])
    ax.set(xlim=(-3.2, -1.38), ylim=(-.5, 3.5), xlabel="Mean negative log-likelihood (lower is better)")
    ax.grid(axis="x", color=GRID, lw=.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_yticks(range(3, -1, -1), list(plots))
    ax.xaxis.set_major_locator(MultipleLocator(.4))
    for x, name, color in zip([1.16, 1.34, 1.52], ["GBM", "Merton", "ΔNLL"], [BLUE, RUST, INK]):
        ax.text(x, 1.02, name, transform=ax.transAxes, ha="right", color=color, fontsize=10)
    for i, p in enumerate(plots.values()):
        a, b = p["scores"]
        ax.plot([a, b], [3-i, 3-i], lw=1, color=GRAY)
        for x, marker, color, name in [(a, "s", BLUE, "GBM"), (b, "D", RUST, "Merton")]:
            ax.plot(x, 3-i, marker=marker, ms=5, color=color, label=name if i == 0 else None)
        for x, v, color in zip([1.16, 1.34, 1.52], [a, b, a-b], [BLUE, RUST, INK]):
            ax.text(x, 3-i, f"{v:+.4f}".replace("-", "−"), transform=ax.get_yaxis_transform(),
                    va="center", ha="right", fontsize=10, color=color)
    ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.04), handlelength=1)
    save(fig, folder / "03_scores.png", 3,
         "Positive ΔNLL favors Merton. Each pair compares the two densities on the same 350 test days.")


def heaviness(folder, plots):
    fig = page("Training tail heaviness and held-out model improvement")
    ax = fig.add_axes([.12, .23, .83, .60])
    ax.set(xlim=(0, 33), ylim=(-.025, .60), xlabel="Training excess kurtosis",
           ylabel="Test ΔNLL  (GBM − Merton)")
    ax.axhline(0, lw=.65, color=GRAY)
    ax.grid(axis="y", lw=.5, color=GRID)
    for ticker, p in plots.items():
        x, y = p["kurtosis"], p["gain"]
        ax.plot(x, y, "o", color=BLUE, ms=6)
        ax.annotate(ticker, (x, y), xytext=(8, 3 if ticker == "NVDA" else -3),
                    textcoords="offset points", fontsize=10)
    save(fig, folder / "04_kurtosis.png", 4,
         "GameStop shows the largest gain. Four selected stocks cannot establish a general relationship.")


def history(folder, dates, plots):
    fig = page("Nvidia and GameStop daily log returns", 5.6)
    axes = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=.105, right=.965, top=.80, bottom=.155, hspace=.42)
    for ax, (ticker, start, end, label) in zip(axes, [
            ("NVDA", "2023-01-01", "2025-01-01", "2023–2024"),
            ("GME", "2021-01-01", "2021-02-01", "January 2021")]):
        p = plots[ticker]
        r = p["returns"]
        extreme = abs(r) > p["cutoffs"][2]
        ax.axvspan(np.datetime64(start), np.datetime64(end), color="#e6ebef")
        ax.axvline(dates[len(p["train"])], color=INK, lw=.8, ls=":")
        ax.axhline(0, lw=.5, color=GRAY)
        ax.vlines(dates, 0, 100 * r, color="#5d7182", lw=.5)
        ax.scatter(dates[extreme], 100 * r[extreme], s=10, color=RUST, zorder=4)
        ax.set_title(f"{STOCKS[ticker]}  ({ticker})", loc="left", fontsize=11, pad=6)
        ax.set_title(f"{label} shaded", loc="right", fontsize=10, color=GRAY, pad=6)
        ax.set(xlim=(np.datetime64("2020-01-01"), dates[-1] + np.timedelta64(10, "D")),
               ylabel="Log return (%)")
        ax.yaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    save(fig, folder / "S1_history.png", "S1",
         "Dots mark moves beyond the training 99th percentile of |r|. Dotted lines mark the test boundary.")


@plt.rc_context(STYLE)
def make_figures(folder, dates, plots):
    distributions(folder, plots)
    exceedances(folder, plots)
    scores(folder, plots)
    heaviness(folder, plots)
    history(folder, dates, plots)
    absolute_tails(folder, plots)
