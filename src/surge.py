"""Reproduce the supplementary January 2021 GameStop stress test."""

import numpy as np
from matplotlib.ticker import NullLocator

from . import gbm, merton
from .data import load_panel
from .figures import BLUE, GRAY, GRID, INK, RUST, STYLE, plt


@plt.rc_context(STYLE)
def make_surge(path):
    dates, panel = load_panel()
    train = panel["GME"][dates < np.datetime64("2021-01-01")]
    test = panel["GME"][dates.astype("datetime64[M]") == np.datetime64("2021-01")]
    g = gbm.fit(train)
    theta, runs, _ = merton.fit(train)
    cutoff = np.quantile(abs(train), .99)
    hits = abs(test) > cutoff
    if (len(train), len(test), hits.sum()) != (252, 19, 7) or not all(ok for ok, _, _ in runs):
        raise ValueError("January 2021 sample or convergence changed")

    fig = plt.figure(figsize=(9.3, 5.45))
    fig.text(.058, .91, "GameStop’s January 2021 surge", fontsize=17)
    fig.text(.058, .847, "Models fitted on 252 daily returns in 2020 and tested on all 19 trading days in January 2021.",
             fontsize=11, color=GRAY)
    left = fig.add_axes([.106, .265, .365, .45])
    right = fig.add_axes([.602, .265, .358, .45])
    left.set_title("(a)  Daily returns in January", loc="left", fontsize=12, pad=11)
    right.set_title("(b)  Absolute-return tails", loc="left", fontsize=12, pad=11)
    left.axhspan(-100*cutoff, 100*cutoff, facecolor="#e8eef3", zorder=0)
    left.axhline(0, lw=.7, color=INK)
    for sign in (-1, 1):
        left.axhline(sign*cutoff*100, ls=(0, (3, 2)), lw=.8, color=GRAY)
    left.bar(np.arange(len(test)), 100*test, width=.68, color=np.where(hits, INK, "#778ea0"), zorder=3)
    left.set(xlim=(-.8, 18.8), ylim=(-70, 100), yticks=np.arange(-60, 101, 20),
             xlabel="Trading date in January 2021", ylabel="Daily log return (%)")
    left.set_xticks([0, 5, 10, 14, 18], ["4", "11", "19", "25", "29"])
    left.annotate(f"+{100*test.max():.1f}%", xy=(test.argmax(), 100*test.max()),
                  xytext=(0, 5), textcoords="offset points", ha="center", fontsize=10)
    left.text(.035, .07, f"2020 cutoff: ±{100*cutoff:.2f}%", transform=left.transAxes, fontsize=10, color=INK)
    xs = np.unique(np.r_[0, abs(test)[abs(test) < .60], .60])
    emp = (abs(test[:, None]) > xs).mean(0)
    right.step(100*xs, 100*emp, where="post", color=INK, lw=1.45, label="January data")
    grid = np.linspace(0, .6, 801)
    right.plot(100*grid, 100*gbm.tail(grid, *g), "--", color=BLUE, lw=1.65, label="GBM")
    right.plot(100*grid, 100*merton.tail(grid, theta), color=RUST, lw=1.65, label="Merton")
    right.set(yscale="log", ylim=(.001, 135), xlim=(0, 60), xticks=np.arange(0, 61, 10),
              xlabel="Absolute log-return cutoff (%)", ylabel="Exceedance probability (%)")
    right.set_yticks([.001, .01, .1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    right.yaxis.set_minor_locator(NullLocator())
    right.legend(loc="lower left", fontsize=9.5, handlelength=2.0, handletextpad=.65, borderaxespad=.2)
    for ax in (left, right):
        ax.grid(axis="y", color=GRID, lw=.48)
    fig.text(.058, .109, "Figure S3.", fontsize=10.5, weight="bold")
    fig.text(.146, .109, f"On {hits.sum()} of {len(test)} days, absolute returns exceeded the 2020 "
             f"99th percentile ({cutoff:.2%}).", fontsize=10.5)
    fig.text(.146, .065, f"GBM predicted {len(test)*gbm.tail(cutoff, *g):.2f} such days on average "
             f"and Merton predicted {len(test)*merton.tail(cutoff, theta):.2f}. "
             "Each tick down in (b) divides probability by ten.", fontsize=10.5)
    fig.savefig(path, dpi=360)
    plt.close(fig)
