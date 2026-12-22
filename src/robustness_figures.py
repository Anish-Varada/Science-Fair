"""Three paper figures drawn directly from the frozen supplement's result tables."""

import csv
import numpy as np

from .figures import BLUE, GRAY, GRID, INK, RUST, STYLE, plt

TEAL = "#247565"


def finish(fig, folder, name, caption):
    number = name[:2]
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
    finish(fig, folder, "18_sector_likelihood",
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
    fig.text(.142, .085, "Both sums use all 350 days as the denominator. Extremes exceed the 90th percentile.",
             fontsize=10)
    finish(fig, folder, "19_volatility_contributions",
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
    finish(fig, folder, "20_extreme_calibration",
           "Shorter bars indicate closer forecasts. Each panel starts at zero and uses its own scale.")


@plt.rc_context({**STYLE, "pdf.fonttype": 42, "hatch.linewidth": .4})
def render(results, folder):
    def rows(name):
        with (results/(name+".csv")).open(newline="") as f:
            return list(csv.DictReader(f))

    ci = {r["group"]: r for r in rows("diagnostics/block_intervals") if r["block_days"] == "5"}
    groups = {r["group"]: r for r in rows("volatility_summary")}
    sector_figure(folder, [r for r in rows("asset_manifest") if r["role"] == "core"], ci)
    contribution_figure(folder, groups, ci)
    calibration_figure(folder, groups)
