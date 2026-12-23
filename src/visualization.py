"""Five paper figures. Units on density axes are per percentage point."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.stats import norm

from . import merton
from .evaluation import read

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


def density(ax, train, g, theta, limit, width):
    """Normalize over the full training sample before zooming in on the center."""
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
            transform=ax.transAxes, color=GRAY, bbox=dict(fc="white", ec="none", pad=1))


TEAL = "#247565"


def finish(fig, folder, name, caption):
    number = int(name[:2])
    fig.text(.05, .036, f"Figure {number}.", fontsize=10, weight="bold")
    fig.text(.142, .036, caption, fontsize=10)
    fig.savefig(folder/(name+".png"), dpi=360, metadata={"Description": caption})
    fig.savefig(folder/(name+".pdf"), metadata={"CreationDate": None, "Subject": caption})
    plt.close(fig)


def interval(ax, y, row, key, color, marker):
    val, lo, hi = [float(row[key+s]) for s in ("", "_lo", "_hi")]
    ax.hlines(y, lo, hi, color=color, lw=1.05)
    ax.vlines([lo, hi], y-.08, y+.08, color=color, lw=.85)
    ax.plot(val, y, marker, ms=5, color=color, mec="white", mew=.38)


def forest(ax):
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=.48)
    ax.axvline(0, color=INK, lw=.8)


def sector_figure(folder, core, ci):
    fig = plt.figure(figsize=(8.2, 10.2))
    fig.text(.05, .944, "Cross-sector likelihood performance", fontsize=16)
    fig.text(.05, .905, "Mean test log score per day, Merton minus GBM", color=GRAY, fontsize=11)
    ax = fig.add_axes([.388, .115, .477, .738])
    forest(ax)
    ax.set(xlim=(-.12, .72), ylim=(-.57, 32.57), xticks=np.arange(-1, 8)*.1)
    ax.set_xlabel("Mean log-score difference", labelpad=7)
    pos = ax.get_yaxis_transform()
    for x, label, ha in [(-.71, "Sector", "left"), (-.048, "Stock", "right"), (1.164, "Gain", "right")]:
        ax.text(x, 33.15, label, weight="bold", ha=ha, va="center", transform=pos, fontsize=10)
    for i, row in enumerate(core):
        s, y = row["stock"], 32-i
        val = float(ci[s]["total"])
        color, marker = (RUST, "o") if val > 0 else (BLUE, "s")
        if i % 3 == 0:
            ax.plot([-.71, 1.17], [y+.51]*2, color=GRID, lw=.58, transform=pos, clip_on=False)
            ax.text(-.71, y-1, row["sector"], transform=pos, va="center", fontsize=10.2)
        ax.text(-.048, y, s, ha="right", transform=pos, fontsize=9.6, va="center")
        ax.text(1.164, y, f"{val:+.3f}".replace("-", "−"), ha="right",
                va="center", transform=pos, fontsize=10, color=color)
        interval(ax, y, ci[s], "total", color, marker)
    for marker, color, label in (("s", BLUE, "GBM higher"), ("o", RUST, "Merton higher")):
        ax.plot([], [], marker, color=color, label=label, ms=5)
    fig.legend(loc="center right", bbox_to_anchor=(.967, .909), ncol=2, handlelength=.7,
               columnspacing=1.15)
    finish(fig, folder, "02_sector_likelihood",
           "Lines show 95% moving-block intervals over 350 test days. Each block spans five trading days.")


def contribution_figure(folder, groups, ci):
    fig = plt.figure(figsize=(8.2, 4.95))
    fig.text(.05, .90, "Ordinary and extreme contributions by training volatility", fontsize=15)
    fig.text(.05, .822, "Mean daily log-score gain across 11 stocks per group", color=GRAY)
    ax = fig.add_axes([.21, .245, .72, .482])
    forest(ax)
    ax.set(xlim=(-.081, .128), ylim=(-.53, 2.55), xticks=np.arange(-4, 7)*.02)
    ax.set_xlabel("Contribution to Merton’s mean daily advantage", labelpad=7)
    for i, name in enumerate(groups):
        y = 2-i
        ax.text(-.048, y, name, va="center", ha="right", transform=ax.get_yaxis_transform(), fontsize=11.5)
        for offset, key, color, marker in [(.158, "ordinary", TEAL, "o"), (-.158, "extreme", INK, "D")]:
            interval(ax, y+offset, ci[name], key, color, marker)
            v = float(ci[name][key])
            edge = float(ci[name][key+("_hi" if v >= 0 else "_lo")])
            ax.annotate(f"{v:+.3f}".replace("-", "−"), (edge, y+offset),
                        va="center", ha="left" if v >= 0 else "right", fontsize=10, color=color,
                        xytext=(6 if v >= 0 else -6, 0), textcoords="offset points",
                        bbox=dict(fc="white", ec="none", pad=.45))
            if i == 0:
                ax.plot([], [], marker, color=color, label=key.capitalize(), ms=5)
    fig.legend(loc="center right", bbox_to_anchor=(.958,.831), ncol=2, handlelength=.8,
               columnspacing=1.2)
    fig.text(.142, .085, "Both sums use all 350 days. Extremes exceed the 90th percentile of |r| in training.",
             fontsize=10)
    finish(fig, folder, "03_volatility_contributions",
           "Lines show 95% intervals from five-day blocks resampled on the same dates across stocks.")


def calibration_figure(folder, groups):
    fig = plt.figure(figsize=(8.2, 4.95))
    fig.text(.05, .9, "Extreme-event calibration by training volatility", fontsize=15)
    fig.text(.05, .819, "Mean absolute frequency error across 11 stocks per group", color=GRAY)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.163, bottom=.253, top=.647, right=.965, wspace=.25)
    for j, (ax, q, limit) in enumerate(zip(axes, (90, 95, 99), (12, 5, 1.3))):
        ax.set_title(f"{q}th percentile", loc="left", pad=10, fontsize=11.5)
        ax.set(xlim=(0, limit), ylim=(-.49,2.49), yticks=[])
        ax.set_xticks([[0, 3, 6, 9, 12], [0, 1, 2, 3, 4, 5], [0,.3,.6,.9,1.2]][j])
        ax.grid(axis="x", color=GRID, lw=.48)
        for i, (group, r) in enumerate(groups.items()):
            y = 2-i
            if j == 0:
                ax.text(-.085, y, group, ha="right", va="center", transform=ax.get_yaxis_transform())
            for shift, label, color in [(.146,"GBM",BLUE),(-.146,"Merton",RUST)]:
                val = float(r[f"{label.lower()}_mae{q}_pp"])
                ax.barh(y+shift, val, height=.223, color=color, hatch="///" if label == "GBM" else "",
                        edgecolor="white", lw=.25, label=label if not i else None)
                ax.text(val+.025*limit, y+shift, f"{val:.2f}", va="center", fontsize=9.5, color=color,
                        bbox=dict(fc="white", ec="none", pad=.22))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="center right",
               bbox_to_anchor=(.954,.826), handlelength=1.35, columnspacing=1.1)
    fig.text(.56, .147, "Absolute error (percentage points)", ha="center")
    finish(fig, folder, "05_extreme_calibration",
           "Shorter bars indicate closer forecasts. Each panel starts at zero and uses its own scale.")


def training_figure(folder, core, training, models):
    """Select the median training SD in each of the three volatility groups."""
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 4.85))
    fig.subplots_adjust(left=.097, right=.96, bottom=.255, top=.659, wspace=.32)
    fig.text(.05, .9, "Fitted distributions at three volatility levels", fontsize=15)
    fig.text(.05, .816, "Median training volatility within each group", color=GRAY)
    order = sorted(core, key=lambda row: float(row["daily_sd_pct"]))
    for ax, row in zip(axes, order[5::11], strict=True):
        s = row["stock"]
        g, t, *_ = models[s]
        limit = 2*np.ceil(200*g[1])
        density(ax, training[s], g, t, limit, limit/16)
        ax.set_title(f"{row['volatility']}   ·   {s}", loc="left", fontsize=11.5, pad=10)
    axes[0].set_ylabel("Density per percentage point", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center right",
               bbox_to_anchor=(.972, .825), ncol=3, columnspacing=1.1, handlelength=1.6)
    fig.text(.53, .136, "Daily log return (%)", ha="center")
    finish(fig, folder, "01_training",
           "Each histogram uses 1,400 training days. Axes vary by stock. Counts indicate values beyond the plot.")


def region_figure(folder, core, models, parts, estimates):
    """Show the median overall score pair, then the paired 33-stock estimates."""
    s = sorted(core, key=lambda name: float(parts[name]["total"]))[len(core)//2]
    g, t, *_ = models[s]
    roots = np.array([float(x) for x in parts[s]["roots_pct"].split(" | ")])
    fig = plt.figure(figsize=(8.2, 7.65))
    fig.text(.05, .936, "Where the likelihood gain comes from", fontsize=16)
    fig.text(.05, .887, f"(a)   Fitted densities for {s}, the stock with the median test gain", fontsize=12)
    ax = fig.add_axes([.12, .523, .83, .282])
    x = np.linspace(-16, 16, 2401)
    y = np.exp(merton.logpdf(x/100, t))/100
    edges = np.r_[-16, roots, 16]
    for l, r, name, color in zip(edges[:-1], edges[1:],
                                 ("Far tail", "Intermediate", "Center", "Intermediate", "Far tail"),
                                 (RUST, BLUE, TEAL, BLUE, RUST)):
        ax.axvspan(l, r, color=color, alpha=.067, lw=0)
        ax.text((l+r)/2, 1.042, name, ha="center", color=color,
                transform=ax.get_xaxis_transform(), fontsize=10.5)
    ax.plot(x, norm.pdf(x/100, *g)/100, "--", lw=1.7, color=BLUE, label="GBM")
    ax.plot(x, y, lw=1.8, color=RUST, label="Merton")
    ax.vlines(roots, 0, y.max()*1.15, colors=GRAY, ls=":", lw=.85)
    ax.scatter(roots, norm.pdf(roots/100, *g)/100, color=INK, edgecolor="white",
               linewidth=.6, s=24, zorder=5, label="Crossings")
    ax.set(xlim=(-16, 16), ylim=(0, y.max()*1.15), xticks=np.arange(-16, 17, 4),
           xlabel="Daily log return (%)", ylabel="Density per percentage point")
    ax.legend(loc="upper left", fontsize=9.5, labelspacing=.35)
    fig.text(.05, .405, "(b)   Mean contribution per test day across 33 stocks", fontsize=12)
    ax = fig.add_axes([.25, .154, .668, .205])
    forest(ax)
    ax.set(xlim=(-.167,.193), ylim=(-.53,3.53), xticks=np.arange(-3,4)*.05,
           xlabel="Log-score difference per day, Merton minus GBM")
    ax.axhline(.5, lw=.7, color=GRID)
    for j, (key, label, color) in enumerate(zip(
            ("central", "intermediate", "tails", "net"),
            ("Center", "Intermediate", "Far tails", "Total"), (TEAL, BLUE, RUST, INK))):
        row = estimates[key]
        val, lo, hi = (float(row[k]) for k in ("estimate", "low", "high"))
        pos = 3-j
        ax.text(-.055, pos, label, transform=ax.get_yaxis_transform(),
                va="center", ha="right", color=color, weight="bold" if not pos else "normal")
        ax.barh(pos, val, height=.4, color=color, alpha=.19)
        ax.errorbar(val, pos, xerr=[[val-lo], [hi-val]], color=color, marker="o" if pos else "D",
                    ms=5, capsize=3, lw=1.25)
        ax.text(hi+.008, pos, f"{val:+.4f}".replace("-", "−"), va="center", color=color, fontsize=10)
    finish(fig, folder, "04_density_regions",
           "Dots on the curves mark equal density. Intervals use synchronized five-day blocks (95%).")


@plt.rc_context({**STYLE, "pdf.fonttype": 42, "hatch.linewidth": .4})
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
    contribution_figure(folder, groups, ci)
    region_figure(folder, [r["stock"] for r in core], models, parts, estimates)
    calibration_figure(folder, groups)
