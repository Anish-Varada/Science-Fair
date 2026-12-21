"""Final checks using the frozen profile solutions and paired daily score differences."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from main import ROOT, write_table
from src import merton
from src.data import LEVELS, STOCKS, load_panel
from src.figures import BLUE, GRAY, GRID, INK, RUST, STYLE, page, plt, save
from validation import BLOCKS, REPS, SEED, WINDOWS, block_indices, read

GAPS = (1., 2., 3.84)
PARAMETERS = ("m", "sigma", "fixed_lambda", "mu_J", "sigma_J")


def reference(stock, dates, r):
    """Phase 3 and 4 use the 2020–23 reference even for the retrospective two-year fits."""
    u = np.quantile(abs(r[dates < np.datetime64("2024-01-01")]), LEVELS)
    saved = [a for a in read("phase4_sensitivity") if a["stock"] == stock]
    assert_allclose([float(a["cutoff_pct"]) for a in saved], 100*u, atol=1e-12, rtol=0)
    return u


def stability(dates, panel):
    grid = read("validation_profile_grid")
    table, points = [], {}
    for stock in ("TSLA", "GME"):
        u = reference(stock, dates, panel[stock])
        for start, end in WINDOWS:
            period = f"{start}-{end}"
            rows = [r for r in grid if (r["stock"], r["period"]) == (stock, period)]
            theta = np.array([[float(r[key]) for key in PARAMETERS] for r in rows])
            gap = np.array([2*(float(r["free_ll"])-float(r["profile_ll"])) for r in rows])
            assert_allclose(gap, [float(r["lr"]) for r in rows], atol=1e-10, rtol=0)
            if abs(gap.min()) > 1e-6 or not np.isfinite(theta).all():
                raise ValueError(f"Invalid profile for {stock}, {period}")
            prob = np.array([merton.tail(u, t) for t in theta])*100
            points[stock, period] = gap, prob
            for tolerance in GAPS:
                keep = gap <= tolerance
                rates = theta[keep, 2]
                for i, level in enumerate(LEVELS):
                    p = prob[keep, i]
                    lo, hi = p.min(), p.max()
                    table.append(dict(stock=stock, period=period, max_gap=tolerance,
                                      percentile=round(100*level), cutoff_pct=100*u[i],
                                      fits=len(p), lambda_min=rates.min(), lambda_max=rates.max(),
                                      lambda_ratio=rates.max()/rates.min(), min_pct=lo, max_pct=hi,
                                      spread_pp=hi-lo, probability_ratio=hi/lo if lo > 0 else "",
                                      mle_pct=prob[gap.argmin(), i], lambda_at_min=rates[p.argmin()],
                                      lambda_at_max=rates[p.argmax()]))
    return table, points


def resample(change, extreme, idx):
    """One row selection for date, return group and gain. No random denominators."""
    gain = change[idx]
    flags = extreme[idx]
    ordinary = (gain * ~flags).mean(1)
    tail = (gain * flags).mean(1)
    total = gain.mean(1)
    assert_allclose(ordinary + tail, total, atol=1e-14, rtol=0)
    return ordinary, tail, total, flags.sum(1)


def contributions(dates, panel):
    daily = read("phase4_daily")
    previous = read("validation_likelihood") + read("validation_block_sensitivity")
    table = []
    test = dates >= np.datetime64("2026-01-01")
    for stock, r in panel.items():
        sample = [row for row in daily if row["stock"] == stock]
        assert_array_equal([row["date"] for row in sample], dates[test].astype(str))
        assert_allclose([float(row["log_return"]) for row in sample], r[test], atol=1e-14, rtol=0)
        d = np.array([float(row["change"]) for row in sample])
        cutoff = reference(stock, dates, r)[0]
        extreme = abs(r[test]) > cutoff
        assert_array_equal([row["group"] for row in sample], np.where(extreme, "extreme", "ordinary"))
        n = len(d)
        for block in BLOCKS:
            o, e, full, counts = resample(d, extreme, block_indices(n, block))
            prior, = [row for row in previous if row["stock"] == stock
                      and int(row["block_days"]) == block and row["comparison"].startswith("Updated")]
            assert_allclose([d.mean(), *np.quantile(full, [.025, .975])],
                            [float(prior[k]) for k in ("mean_gain", "lower95", "upper95")],
                            atol=1e-12, rtol=0)
            row = dict(stock=stock, block_days=block, n=n, extreme_days=int(extreme.sum()),
                       ordinary_days=int((~extreme).sum()), cutoff_pct=100*cutoff,
                       zero_extreme_samples=int((counts == 0).sum()), seed=SEED, replicates=REPS)
            for name, mask, draws in (("ordinary", ~extreme, o), ("extreme", extreme, e),
                                      ("total", np.ones(n, dtype=bool), full)):
                lo, hi = np.quantile(draws, [.025, .975])
                row[name+"_contribution"] = (d*mask).mean()
                row[name+"_lower95"], row[name+"_upper95"] = lo, hi
                row[name+"_excludes_zero"] = bool(lo > 0 or hi < 0)
                if name != "total":
                    row[name+"_conditional_mean"] = d[mask].mean() if mask.any() else ""
            assert_allclose(row["ordinary_contribution"]+row["extreme_contribution"], d.mean(),
                            atol=1e-14, rtol=0)
            table.append(row)
    return table


@plt.rc_context(STYLE)
def figure13(points):
    fig = page("Tail probabilities across near-equivalent Merton fits", 6.45)
    axes = fig.subplots(2, 3, sharex=True)
    fig.subplots_adjust(left=.114, right=.96, top=.775, bottom=.186, hspace=.43, wspace=.33)
    for row, stock in enumerate(("TSLA", "GME")):
        for col, q in enumerate((90, 95, 99)):
            ax = axes[row, col]
            for (a, b), color, marker in zip(WINDOWS, (BLUE, RUST, INK, "#347a70"), ("o","s","^","D")):
                gap, probs = points[stock, f"{a}-{b}"]
                use = gap <= GAPS[-1]
                ax.plot(gap[use], probs[use, col], ls="none", marker=marker, color=color,
                        ms=3.25, mew=.35, mec="white", label=f"{a}–{b%100:02d}")
            ax.set_title(f"{stock}   ·   {q}th percentile", loc="left", fontsize=11, pad=8)
            ax.set(xlim=(-.13, 3.98), xticks=[0, 1, 2, 3.84], xticklabels=["0", "1", "2", "3.84"])
            ax.grid(axis="y", color=GRID, lw=.5)
            ax.set_ylim(0, [12, 8, 1.6][col])
            if col == 2:
                ax.set_yticks([0, .4, .8, 1.2, 1.6])
            if stock == "GME" and col == 2:
                ax.set_ylim(-.035, 1.6)
    fig.legend(*axes[0,0].get_legend_handles_labels(), ncol=4, loc="center",
               bbox_to_anchor=(.52, .86), handlelength=1, markerscale=1.7)
    fig.text(.023, .485, "Predicted exceedance probability (%)", rotation=90, va="center")
    fig.text(.54, .106, r"Twice the training log-likelihood loss,  $D$", ha="center")
    save(fig, ROOT/"figures/13_prediction_stability.png", 13,
         "Each point is a refitted profile solution. Cutoffs use 2020–23 returns. Scales vary by column.")


@plt.rc_context(STYLE)
def figure14(table):
    fig = page("Where did updating improve the 2026 log score?", 5.5)
    fig.text(.055, .85, "Each contribution uses all 243 days. Counts show days beyond the 90th-percentile cutoff.",
             fontsize=10, color=GRAY)
    for j, (group, color, ticks) in enumerate([("ordinary", BLUE, [0, .04, .08, .12]),
                                              ("extreme", RUST, [-.01, 0, .01, .02])]):
        ax = fig.add_axes([.207+j*.411, .25, .342, .465])
        ax.set_title(group.capitalize()+" days", loc="left", fontsize=12, pad=12)
        ax.set_ylim(-.5, 3.5)
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.grid(axis="x", color=GRID, lw=.45)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=INK, lw=.8)
        ax.set_yticks([])
        for i, r in enumerate([r for r in table if r["block_days"] == 5]):
            y = 3-i
            val, lo, hi = [r[group+"_"+k] for k in ("contribution","lower95","upper95")]
            ax.hlines(y, lo, hi, color=color, lw=1.55)
            ax.vlines([lo,hi], y-.075, y+.075, color=color, lw=1)
            ax.plot(val, y, "o", color=color, ms=5)
            if j == 0:
                ax.text(-.08, y, f'{r["stock"]}   ({r["extreme_days"]})', ha="right", va="center",
                        transform=ax.get_yaxis_transform(), fontsize=10.5)
    fig.text(.58, .13, "Contribution to mean daily log-likelihood gain", ha="center")
    save(fig, ROOT/"figures/14_contribution_intervals.png", 14,
         "Bars show 95% paired bootstrap intervals using five-day blocks. Horizontal scales differ.")


def main():
    dates, panel = load_panel()
    fits, points = stability(dates, panel)
    groups = contributions(dates, panel)
    for name, rows in [("prediction_stability", fits), ("contributions", groups)]:
        write_table(f"verification_{name}.csv", list(rows[0]), [list(r.values()) for r in rows])
    figure13(points)
    figure14(groups)


if __name__ == "__main__":
    main()
