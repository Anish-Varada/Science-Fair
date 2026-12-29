"""Six paper figures. Units on density axes are per percentage point."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from . import merton
from .evaluation import read


def finish(fig, folder, name):
    fig.tight_layout()
    fig.savefig(folder / (name + ".png"), dpi=360)
    fig.savefig(folder / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def training_figure(folder, core, training, models):
    """Use the median training volatility in each group and normalize before zooming."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))
    order = sorted(core, key=lambda row: float(row["daily_sd_pct"]))
    for ax, row in zip(axes, order[5::11], strict=True):
        stock = row["stock"]
        g, t, *_ = models[stock]
        limit = 2*np.ceil(200*g[1])
        width = limit/16
        returns = 100*training[stock]
        extent = int(np.ceil(max(abs(returns))/width)) + 1
        bins = (np.arange(-extent, extent+1) - .5)*width
        x = np.linspace(-limit, limit, 1201)
        ax.hist(returns, bins=bins, density=True, label="Training")
        ax.plot(x, norm.pdf(x/100, *g)/100, label="GBM")
        ax.plot(x, np.exp(merton.logpdf(x/100, t))/100, label="Merton")
        ax.set(title=f"{stock} ({row['volatility']} volatility)", xlim=(-limit, limit),
               xlabel="Daily log return (%)")
    axes[0].set_ylabel("Density per percentage point")
    axes[-1].legend(loc='upper right')
    finish(fig, folder, "01_training")


def sector_figure(folder, core, ci):
    fig, ax = plt.subplots(figsize=(8, 10))
    for index, row in enumerate(core):
        stock = row["stock"]
        estimate = ci[stock]
        value, low, high = (float(estimate[k]) for k in ("total", "total_lo", "total_hi"))
        ax.errorbar(value, index, xerr=[[value-low], [high-value]], fmt="o", color="C0")
    ax.set_yticks(range(len(core)), [f"{r['sector']}  {r['stock']}" for r in core])
    ax.invert_yaxis()
    ax.axvline(0, linestyle="--", color="black")
    ax.set(title="Test scores by stock (95% block intervals)", xlabel="Daily log score, Merton minus GBM")
    finish(fig, folder, "02_sector_likelihood")


def contributions(ax, rows, labels, key):
    """Plot mean contributions and pointwise five-day block intervals."""
    values = np.array([float(row[key]) for row in rows])
    low = np.array([float(row["low"]) for row in rows])
    high = np.array([float(row["high"]) for row in rows])
    ax.bar(labels, values, yerr=[values-low, high-values], capsize=3)
    ax.axhline(0, color="black")
    ax.set_ylabel("Log-score gain per stock-day")


def magnitude_figure(folder, bands, bounds):
    fig, ax = plt.subplots()
    ranges = ("Below 50th", "50th–90th", "90th–99th", "Above 99th")
    labels = [f"{name.title()}\n{cutoff}" for name, cutoff in zip(bands, ranges, strict=True)]
    contributions(ax, [bounds[name] for name in bands], labels, "daily")
    ax.set_title("Contribution by return magnitude (Merton minus GBM)")
    ax.set_ylabel("Contribution to overall gain per stock-day")
    ax.set_xlabel("Training percentiles of absolute returns (95% block intervals)")
    finish(fig, folder, "03_magnitude")


def decile_figure(folder, bins, bounds):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels = [f"{j*10}–{(j+1)*10}" for j in range(10)]
    contributions(ax, [bounds[name] for name in bins], labels, "daily")
    ax.set(title="Test scores by decile (Merton minus GBM)",
           xlabel="Training percentile of absolute daily log return")
    finish(fig, folder, "04_deciles")


def region_figure(folder, core, models, parts, estimates):
    """Show the median overall score pair and the contributions across 33 stocks."""
    stock = sorted(core, key=lambda name: float(parts[name]["total"]))[len(core)//2]
    g, t, *_ = models[stock]
    roots = np.array([float(x) for x in parts[stock]["roots_pct"].split(" | ")])
    fig, (ax, summary) = plt.subplots(2, 1, figsize=(7, 8))
    x = np.linspace(-16, 16, 2401)
    ax.plot(x, norm.pdf(x/100, *g)/100, label="GBM")
    ax.plot(x, np.exp(merton.logpdf(x/100, t))/100, label="Merton")
    ax.scatter(roots, norm.pdf(roots/100, *g)/100, label="Crossings", zorder=3)
    for root in roots:
        ax.axvline(root, linestyle=":", color="black")
    ax.set(title=f"{stock} fitted densities", xlabel="Daily log return (%)",
           ylabel="Density per percentage point")
    ax.legend(loc="upper left")
    keys = ("central", "intermediate", "tails", "net")
    contributions(summary, [estimates[k] for k in keys], ["Center", "Shoulders", "Far tails", "Total"],
                  "estimate")
    summary.set_title("Merton minus GBM across 33 stocks")
    finish(fig, folder, "05_density_regions")


def calibration_figure(folder, groups):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.5))
    x = np.arange(len(groups))
    for ax, q in zip(axes, (90, 95, 99), strict=True):
        for offset, model in [(-.2, "GBM"), (.2, "Merton")]:
            values = [float(row[f"{model.lower()}_mae{q}_pp"]) for row in groups.values()]
            ax.bar(x+offset, values, width=.4, label=model)
        ax.set_xticks(x, list(groups))
        ax.set_title(f"{q}th percentile")
        ax.set_xlabel("Training volatility")
    axes[0].set_ylabel("Mean absolute error (percentage points)")
    axes[0].legend(loc='upper left')
    finish(fig, folder, "06_extreme_calibration")


@plt.style.context("default")
def render(folder, training, models):
    """Use the same core membership, full precision tables and style in every plot."""
    folder.mkdir(exist_ok=True, parents=True)
    ci = {r["group"]: r for r in read("supplementary/block_intervals") if r["block_days"] == "5"}
    groups = {r["group"]: r for r in read("tables/volatility_summary")}
    core = [r for r in read("tables/asset_manifest") if r["role"] == "core"]
    parts = {r["stock"]: r for r in read("tables/likelihood_contributions")}
    estimates = {r["metric"]: r for r in read("supplementary/region_intervals")
                 if r["block_days"] == "5" and r["group"] == "All"}
    training_figure(folder, core, training, models)
    sector_figure(folder, core, ci)
    bounds = {r["band"]: r for r in read("supplementary/magnitude_intervals") if r["block_days"] == "5"}
    bands = {r["band"]: r for r in read("tables/magnitude") if r["group"] == "All"}
    bins = {r["band"]: r for r in read("tables/deciles") if r["group"] == "All"}
    magnitude_figure(folder, bands, bounds)
    decile_figure(folder, bins, bounds)
    region_figure(folder, [r["stock"] for r in core], models, parts, estimates)
    calibration_figure(folder, groups)
