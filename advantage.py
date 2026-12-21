"""Paper Phases 3–4. Compare the frozen Phase 2 models without estimating parameters."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq
from scipy.stats import norm

from main import PARAMS, ROOT, write_table
from reproduce import check_data
from src import gbm, merton
from src.data import LEVELS, STOCKS, load_panel, split_returns
from src.figures import BLUE, GRAY, GRID, INK, RUST, STYLE, page, plt, save
from validation import BLOCKS, COMPARISONS, REPS, SEED, block_indices, read
from verification import resample

# Percent log returns. Include every test observation and all six signed cutoffs.
LIMITS = {"TSLA": (-17, 17), "NVDA": (-17, 29), "GME": (-42, 42), "ED": (-5.3, 5.3)}


def advantage(x, g, theta):
    return merton.logpdf(x, theta) - norm.logpdf(x, *g)


def samples():
    """Use full precision from the archived fits and cross-check the Phase 2 exports."""
    dates, panel = load_panel()
    scores = {r["Stock"]: r for r in read("phase2_performance")}
    fits = {r["ticker"]: r for r in read("summary")}
    tails = read("tails")
    if (str(dates[-350]), str(dates[-1])) != ("2025-07-31", "2026-12-18"):
        raise ValueError("Unexpected Phase 2 calendar")
    for stock, x in panel.items():
        train, test, q = split_returns(x)
        ref, fit = scores[stock], fits[stock]
        assert_array_equal([len(train), len(test)], [1400, 350])
        assert_array_equal([int(ref[k+" observations"]) for k in ("Training", "Testing")],
                           [len(train), len(test)])
        g = float(fit["gbm_m"]), float(fit["gbm_sigma"])
        theta = np.array([float(fit["merton_"+key]) for key in PARAMS])
        rows = [r for r in tails if r["ticker"] == stock]
        u = np.array([float(r["train_cutoff"]) for r in rows])
        assert_allclose(q, u, atol=1e-14, rtol=0)
        assert_allclose([float(r["level"]) for r in rows], LEVELS, atol=1e-14, rtol=0)
        d = advantage(test, g, theta)
        ng, nm = float(ref["GBM NLL"]), float(ref["Merton NLL"])
        assert_allclose([-norm.logpdf(test, *g).mean(), -merton.logpdf(test, theta).mean(),
                         d.mean(), d.mean()], [ng, nm, ng-nm, float(fit["delta_nll"])],
                        atol=1e-12, rtol=0)
        yield stock, test, g, theta, u, d, rows


def decomposition(stock, x, d, cutoff):
    extreme = abs(x) > cutoff
    o, e = d[~extreme], d[extreme]
    assert_allclose(o.sum()+e.sum(), d.sum(), atol=1e-12, rtol=0)
    return dict(stock=stock, cutoff_pct=100*cutoff, n=len(x), ordinary_days=len(o),
                extreme_days=len(e), ordinary_sum=o.sum(), extreme_sum=e.sum(),
                total_sum=d.sum(), ordinary_conditional_mean=o.mean(),
                extreme_conditional_mean=e.mean() if len(e) else "", daily_mean=d.mean(),
                ordinary_merton_wins=int((o > 0).sum()), extreme_merton_wins=int((e > 0).sum()),
                largest_extreme_gain=e.max() if len(e) else "")


def compare_tails(stock, x, g, theta, u, d, rows):
    pg, pm = gbm.tail(u, *g), merton.tail(u, theta)
    for level, cutoff, a, b, saved in zip(LEVELS, u, pg, pm, rows, strict=True):
        mask = abs(x) > cutoff
        n, freq, gain = mask.sum(), mask.mean(), d[mask].sum()
        assert_allclose([n, freq, a, b, gain, d[~mask].sum()],
                        [float(saved[k]) for k in ("test_count", "test_rate", "gbm_prob",
                         "merton_prob", "test_log_gain_above", "test_log_gain_at_or_below")],
                        atol=1e-12, rtol=0)
        # On E, log f = log P(E) + log f(. | E). Neither summand scores non-events.
        mass = n*np.log(b/a)
        conditional = ((merton.logpdf(x[mask], theta)-np.log(b))
                       - (norm.logpdf(x[mask], *g)-np.log(a))).sum()
        assert_allclose(mass+conditional, gain, atol=1e-12, rtol=0)
        yield dict(stock=stock, percentile=round(level*100), cutoff_pct=100*cutoff, n=len(x),
                   extreme_days=n, observed_pct=100*freq, gbm_pct=100*a, merton_pct=100*b,
                   gbm_error_pp=100*abs(a-freq), merton_error_pp=100*abs(b-freq),
                   extreme_sum=gain, extreme_conditional_mean=gain/n if n else "",
                   log_mass_term=mass, within_tail_term=conditional)


def score_split(x, g, theta, cutoff, pg, pm):
    """Per-day Bernoulli and within-region log scores, Merton minus GBM."""
    event = abs(x) > cutoff
    lg = np.where(event, np.log(pg), np.log1p(-pg))
    lm = np.where(event, np.log(pm), np.log1p(-pm))
    conditional = (merton.logpdf(x, theta)-lm) - (norm.logpdf(x, *g)-lg)
    return lm-lg, conditional


def occurrence_scores(stock, x, g, theta, u, d, rows):
    """The same total is partitioned three ways, once per frozen cutoff."""
    for q, cutoff, saved in zip(LEVELS, u, rows, strict=True):
        pg, pm = float(saved["gbm_prob"]), float(saved["merton_prob"])
        occurrence, conditional = score_split(x, g, theta, cutoff, pg, pm)
        event = abs(x) > cutoff
        assert_allclose(occurrence+conditional, d, atol=1e-13, rtol=0)
        total = occurrence.sum()+conditional.sum()
        assert_allclose([total, (occurrence+conditional)[event].sum(),
                         (occurrence+conditional)[~event].sum()],
                        [d.sum(), float(saved["test_log_gain_above"]),
                         float(saved["test_log_gain_at_or_below"])], atol=1e-12, rtol=0)
        yield dict(stock=stock, percentile=round(100*q), n=len(x), events=int(event.sum()),
                   gbm_pct=100*pg, merton_pct=100*pm, occurrence=occurrence.sum(),
                   conditional=conditional.sum(), total=total)


def shape(stock, x, g, theta, u, d):
    """Locate sign changes on the displayed domain and isolate the weighted K=0 density."""
    m, sd, rate, jump, jsd = theta
    grid = np.linspace(*LIMITS[stock], 6001)/100
    if grid[0] > min(x.min(), -u.max()) or grid[-1] < max(x.max(), u.max()):
        raise ValueError(f"{stock} display excludes data or cutoffs")
    values = advantage(grid, g, theta)
    changes = np.flatnonzero(np.diff(np.signbit(values)))
    roots = np.array([brentq(advantage, grid[i], grid[i+1], args=(g, theta)) for i in changes])
    if len(roots) != 4 or advantage(0., g, theta) <= 0:
        raise ValueError(f"Revisit the observed five-region summary for {stock}")
    central = (roots[1] < x) & (x < roots[2])
    outer = (x < roots[0]) | (x > roots[-1])
    assert_array_equal(d > 0, central | outer)
    p0 = np.exp(-rate)
    var = sd**2+rate*(jump**2+jsd**2)
    z = p0*norm.pdf(0, m, sd)/norm.pdf(0, *g)
    row = dict(stock=stock, gbm_sd_pct=100*g[1], brownian_sd_pct=100*sd,
               jumps_per_day=rate, zero_jump_pct=100*p0, variance_decimal=var,
               total_sd_pct=100*np.sqrt(var), weighted_zero_to_gbm_at_zero=z,
               merton_to_gbm_at_zero=np.exp(advantage(0., g, theta)),
               zero_term_above_gbm_days=int((norm.logpdf(x, m, sd)-rate > norm.logpdf(x, *g)).sum()))
    row.update({f"crossing_{j}_pct": 100*r for j, r in enumerate(roots, 1)})
    row.update(central_days=int(central.sum()), middle_days=int((~(central | outer)).sum()),
               outer_days=int(outer.sum()), central_sum=d[central].sum(),
               middle_sum=d[~(central | outer)].sum(), outer_sum=d[outer].sum())
    return row, (100*grid, values, 100*x, 100*u)


def uncertainty(stock, d, extreme, previous):
    n = len(d)
    for block in BLOCKS:
        o, e, total, counts = resample(d, extreme, block_indices(n, block))
        row = dict(stock=stock, n=n, extreme_days=int(extreme.sum()), block_days=block,
                   seed=SEED, replicates=REPS, zero_extreme_samples=int((counts == 0).sum()))
        for group, estimate, draws in [("ordinary", d[~extreme].sum()/n, o),
                                        ("extreme", d[extreme].sum()/n, e),
                                        ("total", d.mean(), total)]:
            lo, hi = np.quantile(draws, [.025, .975])
            row[group+"_contribution"] = estimate
            row[group+"_lower95"], row[group+"_upper95"] = lo, hi
            row[group+"_excludes_zero"] = bool(lo > 0 or hi < 0)
        prior, = [a for a in previous if a["stock"] == stock and int(a["block_days"]) == block
                  and a["comparison"] == COMPARISONS[0]]
        assert_allclose([row["total_"+k] for k in ("contribution", "lower95", "upper95")],
                        [float(prior[k]) for k in ("mean_gain", "lower95", "upper95")],
                        atol=1e-12, rtol=0)
        yield row


@plt.rc_context(STYLE)
def figure15(rows):
    fig = page("Where Merton’s likelihood improvement comes from", 5.85)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.115, right=.965, top=.746, bottom=.223, wspace=.26)
    for j, ax in enumerate(axes):
        ax.set_title(["(a)  Total gain by group", "(b)  Mean gain within group"][j],
                     loc="left", fontsize=12, pad=10)
        ax.set(xlim=[(-49, 247), (-2.08, 2.06)][j], ylim=(-.55, 3.55),
               xticks=[(0, 50, 100, 150, 200), (-2, -1, 0, 1, 2)][j])
        ax.set_yticks([3, 2, 1, 0], list(STOCKS))
        ax.tick_params(axis="y", length=0, pad=6)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.5)
        ax.axvline(0, color=INK, lw=.7)
        for group, color, offset in [("ordinary", BLUE, .158), ("extreme", RUST, -.158)]:
            y = 3-np.arange(4)+offset
            key = group+("_conditional_mean" if j else "_sum")
            vals = [r[key] for r in rows]
            ax.barh(y, vals, height=.235, color=color, label=group.capitalize()+" days")
            for pos, value in zip(y, vals):
                label = f"{value:+.3f}" if j else f"{value:+.2f}"
                ax.annotate(label.replace("-", "−"), (value, pos), color=color, fontsize=9.5,
                            bbox=dict(facecolor="white", edgecolor="none", pad=.2),
                            xytext=(4 if value >= 0 else -4, 0), textcoords="offset points",
                            ha="left" if value >= 0 else "right", va="center")
        ax.set_xlabel(["Sum of log-density differences", "Mean log-density difference"][j])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.51, .85),
               ncol=2, handlelength=1.6)
    save(fig, ROOT/"figures/15_likelihood_contributions.png", 15,
         "Positive values favor Merton. Extreme days exceed the training 90th percentile in magnitude.")


@plt.rc_context(STYLE)
def figure16(curves):
    fig = page("Log-density advantage of Merton over GBM", 7.35)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.106, right=.964, top=.78, bottom=.188, hspace=.48, wspace=.225)
    for ax, (stock, (x, y, test, u)) in zip(axes.flat, curves.items()):
        ax.set_title(f"{STOCKS[stock]}  ({stock})", loc="left", pad=8, fontsize=11.5)
        ax.axhline(0, color=INK, lw=.7)
        ax.grid(axis="y", color=GRID, lw=.45)
        for cutoff, label, style in zip(u, ["90th", "95th", "99th"],
                                        [(0, (6, 2)), (0, (3, 2)), (0, (1, 2))]):
            ax.axvline(-cutoff, color=GRAY, lw=.78, ls=style)
            ax.axvline(cutoff, color=GRAY, lw=.78, ls=style, label=label)
        ax.plot(x, np.where(y >= 0, y, np.nan), c=RUST, lw=1.6, label="Merton higher")
        ax.plot(x, np.where(y <= 0, y, np.nan), c=BLUE, lw=1.6, label="GBM higher")
        ax.set_xlim(*LIMITS[stock])
        ax.set_xticks({"TSLA": [-16,-8,0,8,16], "NVDA": [-16,-8,0,8,16,24],
                       "GME": [-40,-20,0,20,40], "ED": [-5,-2.5,0,2.5,5]}[stock])
        # A smooth signed scale keeps the center visible alongside the NVDA outlier.
        ax.set_yscale("asinh", linear_width=.28)
        ticks = {"TSLA": [-.5,0,.5,1.5,3], "NVDA": [-.5,0,.5,2,8,20],
                 "GME": [-2,-.5,0,.5,2,6], "ED": [-1,-.5,0,.5,1.5]}[stock]
        ax.set_yticks(ticks, [f"{v:g}".replace("-", "−") for v in ticks])
        ax.minorticks_off()
        ax.set_ylim(min(ticks[0], y.min())*1.24, max(ticks[-1], y.max())*1.14)
        ax.plot(test, np.full(len(test), -.043), "|", transform=ax.get_xaxis_transform(),
                ms=5, mew=.62, color=INK, alpha=.45, clip_on=False)
        ax.tick_params(axis="x", pad=12, length=0)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    order = [3, 4, 0, 1, 2]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="center",
               bbox_to_anchor=(.516, .857), ncol=5, handlelength=2, columnspacing=1.45)
    fig.text(.022, .49, r"Log-density ratio  $R(r)$   ·   asinh scale", rotation=90, va="center")
    fig.text(.535, .098, "Daily log return (%)", ha="center")
    save(fig, ROOT/"figures/16_log_density_advantage.png", 16,
         "Ticks below each curve show test returns. Vertical lines mark both signs of each training cutoff.")


@plt.rc_context(STYLE)
def figure17(rows):
    fig = page("Confidence intervals for Merton’s likelihood advantage", 6.2)
    for j, group in enumerate(("ordinary", "extreme")):
        ax = fig.add_axes([.195+j*.413, .235, .35, .485])
        ax.set_title(["(a)  Ordinary contribution", "(b)  Extreme contribution"][j],
                     loc="left", fontsize=12, pad=12)
        ax.set(ylim=(-.5,3.5), xlim=[(-.025,.605),(-.05,.224)][j])
        ax.set_xticks([[0,.1,.2,.3,.4,.5,.6],[-.04,0,.05,.1,.15,.2]][j])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=INK, lw=.75)
        ax.grid(axis="x", color=GRID, lw=.45)
        for i, stock in enumerate(STOCKS):
            selected = [r for r in rows if r["stock"] == stock]
            if j == 0:
                ax.text(-.055, 3-i, f'{stock}   ({selected[0]["extreme_days"]})',
                        transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10.5)
            for k, (r, color, marker) in enumerate(zip(selected, (BLUE, RUST, GRAY), ("o","s","D"))):
                y = 3-i+.20*(1-k)
                point, lo, hi = [r[group+"_"+s] for s in ("contribution","lower95","upper95")]
                ax.hlines(y, lo, hi, color=color, lw=1.35)
                ax.vlines([lo,hi], y-.053, y+.053, color=color, lw=.95)
                ax.plot(point, y, marker, ms=4.5, color=color, mec="white", mew=.4,
                        label=f'{r["block_days"]}-day blocks' if not i else None)
        if not j:
            fig.legend(*ax.get_legend_handles_labels(), loc="center", ncol=3, markerscale=1.4,
                       bbox_to_anchor=(.514,.848), handlelength=1)
    fig.text(.572, .132, "Contribution to mean log-likelihood gain over all 350 days", ha="center")
    save(fig, ROOT/"figures/17_advantage_intervals.png", 17,
         "Lines show 95% paired bootstrap intervals. Counts give extreme days. Horizontal scales differ.")


def main():
    check_data()
    previous = read("validation_likelihood")+read("validation_block_sensitivity")
    groups, tails, shapes, intervals, curves = [], [], [], [], {}
    scores = []
    for stock, x, g, theta, u, d, rows in samples():
        groups.append(decomposition(stock, x, d, u[0]))
        tails.extend(compare_tails(stock, x, g, theta, u, d, rows))
        scores.extend(occurrence_scores(stock, x, g, theta, u, d, rows))
        summary, curves[stock] = shape(stock, x, g, theta, u, d)
        shapes.append(summary)
        intervals.extend(uncertainty(stock, d, abs(x) > u[0], previous))
    for name, rows in [("decomposition", groups), ("tails", tails), ("shape", shapes),
                       ("intervals", intervals), ("occurrence", scores)]:
        write_table(f"advantage_{name}.csv", list(rows[0]), [list(r.values()) for r in rows])
    figure15(groups)
    figure16(curves)
    figure17(intervals)


if __name__ == "__main__":
    main()
