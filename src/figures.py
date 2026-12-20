"""Journal figures for daily TSLA log returns. All plotted returns use percent units."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, NullLocator
import numpy as np
from scipy.stats import norm

from . import gbm, merton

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
    fig.text(.131, .048, caption, fontsize=10)
    fig.savefig(path, dpi=360, metadata={"Description": caption})
    plt.close(fig)


def density(ax, train, g, theta=None):
    grid = np.linspace(-25.5, 25.5, 1601)
    ax.grid(axis="y", color=GRID, lw=.45)
    ax.hist(100 * train, bins=np.arange(-25.5, 26, 1), density=True,
            color="#d8dde0", edgecolor="#858e94", linewidth=.4, label="Training data")
    ax.plot(grid, norm.pdf(grid / 100, *g) / 100, color=BLUE, lw=1.65,
            ls="--" if theta is not None else "-", label="GBM")
    if theta is not None:
        ax.plot(grid, np.exp(merton.logpdf(grid / 100, theta)) / 100,
                color=RUST, lw=1.65, label="Merton")
    ax.set(xlim=(-25.5, 25.5), ylim=(0, .155), xlabel="Daily log return (%)",
           ylabel="Density per percentage point")
    ax.yaxis.set_major_locator(MultipleLocator(.03))
    ax.xaxis.set_major_locator(MultipleLocator(5 if theta is None else 10))


@plt.rc_context(STYLE)
def make_figures(folder, dates, returns, n, u, g, theta, rates):
    train = returns[:n]
    fig = page("Distribution of daily TSLA log returns")
    ax = fig.add_axes([.115, .225, .84, .62])
    density(ax, train, g)
    ax.legend(loc="upper right", handlelength=2.8)
    ax.text(.025, .94, f"Training sample,  $n$ = {n:,}",
            transform=ax.transAxes, va="top", fontsize=10)
    observed = np.mean((train >= -.005) & (train < .005))
    fitted = 1 - gbm.tail(.005, *g)
    save(fig, folder / "01_gbm.png", 1,
         f"Within ±0.5% of zero, the observed share is {observed:.1%} and the Gaussian estimate is {fitted:.1%}.")

    fig = page("Daily TSLA log returns and extreme observations")
    ax = fig.add_axes([.105, .22, .77, .565])
    extreme = np.abs(returns) > u[1]
    ax.grid(axis="y", color=GRID, lw=.45)
    ax.axhline(0, color=GRAY, lw=.55)
    ax.axvline(dates[n], color=INK, lw=.7, ls=":")
    for label, x, sample in [("Training", .0, extreme[:n]), ("Test", n / len(returns), extreme[n:])]:
        ax.text(x, 1.06, f"{label}  ({sample.sum()} of {len(sample):,})",
                transform=ax.transAxes, fontsize=10)
    ax.vlines(dates, 0, 100 * returns, color="#687782", lw=.45)
    for sign in (-1, 1):
        y = sign * 100 * u[1]
        ax.axhline(y, color=RUST, ls=(0, (4, 3)), lw=.85)
        ax.text(1.012, y, f"{y:+.2f}%".replace("-", "−"), color=RUST, fontsize=10,
                transform=ax.get_yaxis_transform(), va="center")
    ax.scatter(dates[extreme], 100 * returns[extreme], s=12, color=RUST,
               edgecolor="white", lw=.35, zorder=4)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set(xlim=(np.datetime64("2020-01-01"), dates[-1]), ylim=(-26, 26),
           ylabel="Daily log return (%)", xlabel="Trading date")
    save(fig, folder / "02_extremes.png", 2,
         "Dots mark returns beyond the training cutoff. The vertical line marks the start of testing.")

    fig = page("GBM and Merton fits to TSLA training returns")
    left = fig.add_axes([.105, .23, .36, .535])
    right = fig.add_axes([.60, .23, .36, .535])
    density(left, train, g, theta)
    left.set_title("(a)  Return density", loc="left", fontsize=11, pad=9)
    right.set_title("(b)  Absolute-return tails", loc="left", fontsize=11, pad=9)
    # The empirical survival function is a step at every observed magnitude.
    magnitudes = np.sort(np.abs(train))
    right.step(100 * np.r_[0, magnitudes], 100 * (1 - np.arange(n + 1) / n),
               where="post", color=INK, lw=.95, label="Training data")
    cutoffs = np.linspace(0, .18, 501)
    right.plot(100 * cutoffs, 100 * gbm.tail(cutoffs, *g), "--", color=BLUE, lw=1.5, label="GBM")
    right.plot(100 * cutoffs, 100 * merton.tail(cutoffs, theta), color=RUST, lw=1.5, label="Merton")
    right.set(yscale="log", xlim=(0, 18), ylim=(.001, 110), xlabel="Absolute log-return cutoff (%)",
              ylabel="Exceedance probability (%)")
    right.set_yticks([.001, .01, .1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    right.yaxis.set_minor_locator(NullLocator())
    right.xaxis.set_major_locator(MultipleLocator(3))
    right.grid(axis="y", color=GRID, lw=.45)
    left.legend(loc="upper left", fontsize=9, handlelength=1.9, borderaxespad=.3)
    right.legend(loc="lower left", fontsize=9, handlelength=1.9, borderaxespad=.3)
    save(fig, folder / "03_models.png", 3,
         "The right panel shows the share beyond each cutoff. Each step down the axis is a tenfold decrease.")

    fig = page("Observed and fitted TSLA exceedance probabilities", height=5)
    ax = fig.add_axes([.165, .2, .765, .575])
    positions = np.array([2, 1, 0])
    series = [("Training data", INK, "o", "white"), ("Test data", INK, "o", INK),
              ("GBM", BLUE, "s", BLUE), ("Merton", RUST, "D", RUST)]
    for i, (row, (label, color, marker, fill)) in enumerate(zip(rates, series)):
        y = positions + (.3 - .2 * i)
        ax.plot(100 * row, y, marker=marker, ms=5, mec=color, mfc=fill, mew=.95,
                ls="none", label=label)
        for x, point in zip(100 * row, y):
            ax.annotate(f"{x:.2f}%", (x, point), xytext=(7, 0), textcoords="offset points",
                        va="center", color=color, fontsize=9)
    ax.set_yticks(positions, [f"{v:.2%}\n({q}th)" for q, v in zip([90, 95, 99], u)])
    ax.tick_params(axis="y", length=0, pad=11)
    ax.set(xlim=(0, 12.3), ylim=(-.5, 2.5), xlabel="Probability of exceeding the cutoff (%)")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.grid(axis="x", color=GRID, lw=.5)
    for y in (.5, 1.5):
        ax.axhline(y, color=GRID, lw=.65)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.045), ncol=4, borderaxespad=0,
              handlelength=1, columnspacing=2.1, handletextpad=.55)
    save(fig, folder / "04_exceedances.png", 4,
         "Cutoffs are percentiles of absolute training returns. The same cutoffs apply to the test sample.")
