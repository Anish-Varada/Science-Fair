"""Final statistical checks. Read frozen inputs and write only validation outputs."""

import csv
import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.stats import norm

from main import PARAMS, ROOT, write_table
from phase4 import inputs
from src import gbm, merton
from src.data import LEVELS, STOCKS, load_panel, split_returns
from src.figures import BLUE, GRAY, GRID, INK, RUST, STYLE, page, plt, save

SEED, REPS = 20261221, 2000
BLOCKS = (5, 10, 20)
COMPARISONS = ("Merton minus GBM", "Updated minus older Merton")
WINDOWS = ((2022, 2023), (2024, 2025), (2020, 2023), (2020, 2025))
REF = 3.84


def read(name):
    with (ROOT / "results" / (name + ".csv")).open(newline="") as file:
        return list(csv.DictReader(file))


def export(name, rows):
    header = list(rows[0])
    write_table(f"validation_{name}.csv", header, [[r[k] for k in header] for r in rows])


def fixed_fit(x, scale, rate, start):
    """Phase 3 objective and bounds with log rate held fixed, in training SD units."""
    def unpack(z):
        return np.array([z[0], np.exp(z[1]), rate, z[2], np.exp(z[3])])

    def objective(z):
        lp, score = merton.logpdf(x, unpack(z), gradient=True)
        return -lp.sum(), -score[[0, 1, 3, 4]]

    m, sd, jump, jsd = start
    result = minimize(objective, [m, np.log(sd), jump, np.log(jsd)], method="L-BFGS-B",
                      jac=True, bounds=[(None, None), (np.log(.01), None),
                                        (None, None), (np.log(.0001), None)],
                      options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 500})
    theta = unpack(result.x) * [scale, scale, 1, scale, scale]
    ll = -result.fun - len(x)*np.log(scale)
    return result.success and np.isfinite(ll), ll, theta, str(result.message)


def profile(stock, window, dates, train, companion):
    """Scan in both directions, carrying forward each direction's best solution."""
    scale = train.std()
    x = train/scale
    best, trials, _ = merton.fit(train)
    ll = merton.logpdf(train, best).sum()
    rate = best[2]
    if not (1e-7 < rate < 10):
        raise ValueError(f"Unrestricted rate at boundary for {stock} {window}")
    # Resolve competing low-volatility optima seen at high Tesla intensities.
    extra = np.linspace(2.6, 4.8, 23) if stock == "TSLA" and len(train) < 600 else []
    grid = np.unique(np.r_[np.logspace(-2.5, 1, 57), extra, companion,
                           rate*np.linspace(.5, 1.5, 21)])
    grid = grid[grid <= 10]
    runs = [[] for _ in grid]
    # At high rates the no-jump component can narrow around a cluster of returns.
    # Seed that branch at up to three distinct clusters near the diffusion floor.
    density = np.exp(-.5*((x[:, None]-x)/.012)**2).sum(0)
    centers = []
    for j in density.argsort()[::-1]:
        if all(abs(x[j]-m) > .06 for m in centers):
            centers.append(x[j])
        if len(centers) == 3:
            break

    def scaled(t):
        return t[[0, 1, 3, 4]]/scale

    for reverse in [False, True]:
        warm = scaled(best)
        for i in (reversed(range(len(grid))) if reverse else range(len(grid))):
            lam = grid[i]
            starts = [warm]
            if not reverse:
                # Different allocations of variance and both signs of jump drift.
                starts += [scaled(best)]
                for share, skew in [(.85, .4), (.35, -.4)]:
                    jump = skew*np.sqrt(share/lam)
                    starts.append([x.mean()-lam*jump, np.sqrt(1-share), jump,
                                   np.sqrt(share/lam-jump**2)])
                if lam >= 2:
                    starts += [[c, .012, (x.mean()-c)/lam, 1/np.sqrt(lam)] for c in centers]
            runs[i].extend(fixed_fit(x, scale, lam, s) for s in starts)
            valid = [run for run in runs[i] if run[0]]
            if valid:
                warm = scaled(max(valid, key=lambda r: r[1])[2])

    rows = []
    for lam, attempts in zip(grid, runs):
        good = [r for r in attempts if r[0]]
        if not good:
            raise RuntimeError(f"No convergence at {stock} {window} {lam}: {attempts}")
        _, _, theta, _ = max(good, key=lambda r: r[1])
        val = merton.logpdf(train, theta).sum()
        if val > ll + 1e-6:
            raise RuntimeError(f"Profile exceeds free maximum at {stock} {window} {lam}: {val-ll}")
        boundary = []
        if theta[1] <= .0101*scale:
            boundary.append("sigma")
        if theta[4] <= .000101*scale:
            boundary.append("sigma_J")
        if lam == 10:
            boundary.append("fixed rate ceiling")
        rows.append(dict(stock=stock, period=window, start=dates[0], end=dates[-1], n=len(train),
                         lambda_hat=rate, free_ll=ll, fixed_lambda=lam, profile_ll=val,
                         lr=2*(ll-val), m=theta[0], sigma=theta[1], mu_J=theta[3], sigma_J=theta[4],
                         starts=len(attempts), converged=len(good),
                         best_agreement=sum(abs(r[1]-val) <= 1e-6 for r in good),
                         selected_bounds=" / ".join(boundary) or "none",
                         failures=" | ".join(r[3] for r in attempts if not r[0])))
    assert_allclose(rows[np.argmin(abs(grid-rate))]["lr"], 0, atol=2e-6)
    return rows, sum(ok for ok, _, _ in trials)


def profiles():
    dates, panel = load_panel()
    years = dates.astype("datetime64[Y]").astype(int)+1970
    rates = {(a["stock"], a["period"]): float(a["lambda_per_day"])
             for a in read("phase3_parameters")}
    rates.update({(a["stock"], "2020-"+a["through"]): float(a["lambda_per_day"])
                  for a in read("phase3_performance") if a["model"] == "Merton"})
    diagnostics = {(a["stock"], a["period"]): a for a in read("phase3_diagnostics")}
    data = []
    for stock in ("TSLA", "GME"):
        for i, (start, end) in enumerate(WINDOWS):
            window = f"{start}-{end}"
            pair_start, pair_end = WINDOWS[i + 1 if i % 2 == 0 else i - 1]
            pair = f"{pair_start}-{pair_end}"
            select = (years >= start) & (years <= end)
            rows, count = profile(stock, window, dates[select], panel[stock][select], rates[stock, pair])
            base = rows[0]
            assert_allclose(base["lambda_hat"], rates[stock, window], atol=1e-7)
            assert_allclose(base["free_ll"], float(diagnostics[stock, window]["train_log_likelihood"]),
                            atol=1e-6, rtol=0)
            for r in rows:
                r.update(free_converged=count, companion_lambda=rates[stock, pair])
            data.extend(rows)
            print(stock, window, "free rate", base["lambda_hat"], "failed starts",
                  sum(r["starts"]-r["converged"] for r in rows), flush=True)
    return data


def block_indices(n, length, seed=SEED):
    """Ordinary overlapping blocks sampled with replacement, no end-to-start wrap."""
    if not 1 <= length <= n:
        raise ValueError("Invalid block size")
    rng = np.random.default_rng([seed, n, length])
    starts = rng.integers(n-length+1, size=(REPS, (n+length-1)//length))
    return (starts[..., None]+np.arange(length)).reshape(REPS, -1)[:, :n]


def intervals(stock, comparison, dates, difference):
    if len(dates) != len(difference) or not np.isfinite(difference).all():
        raise ValueError("Invalid dates or log-score differences")
    result = []
    for length in BLOCKS:
        # Reuse block indices across stocks sharing a calendar. Scores are differenced first.
        idx = block_indices(len(difference), length)
        means = difference[idx].mean(axis=1)
        lo, hi = np.quantile(means, [.025, .975])
        result.append(dict(stock=stock, comparison=comparison, mean_gain=difference.mean(),
                           lower95=lo, upper95=hi, excludes_zero=bool(lo > 0 or hi < 0),
                           block_days=length, n=len(dates), start=dates[0], end=dates[-1],
                           replicates=REPS, seed=SEED))
    return result


def brier(test, u, probabilities):
    events = abs(test[:, None]) > u
    actual = events.mean(axis=0)
    scores = ((events[:, None, :] - probabilities[None, :, :])**2).mean(axis=0)
    identity = (probabilities-actual)**2 + actual*(1-actual)
    assert_allclose(scores, identity, atol=1e-14, rtol=0)
    return events.sum(axis=0), actual, scores, abs(scores-identity)


def predictions():
    dates, panel = load_panel()
    saved = {r["ticker"]: r for r in read("summary")}
    previous = {r["Stock"]: r for r in read("phase2_performance")}
    saved_tails = read("tails")
    ci, events = [], []
    for stock, r in panel.items():
        train, test, u = split_returns(r)
        days = dates[len(train):]
        row, prior = saved[stock], previous[stock]
        if (str(days[0]), str(days[-1]), len(test)) != ("2025-07-31", "2026-12-18", 350):
            raise ValueError("Phase 2 test calendar mismatch")
        g = (float(row["gbm_m"]), float(row["gbm_sigma"]))
        assert_allclose(g, gbm.fit(train), atol=1e-14, rtol=0)
        theta = np.array([float(row["merton_"+k]) for k in PARAMS])
        lg, lm = norm.logpdf(test, *g), merton.logpdf(test, theta)
        assert_allclose([-lg.mean(), -lm.mean(), (lm-lg).mean()],
                        [float(prior["GBM NLL"]), float(prior["Merton NLL"]), float(row["delta_nll"])],
                        atol=1e-12, rtol=0)
        ci.extend(intervals(stock, COMPARISONS[0], days, lm-lg))
        probs = np.array([gbm.tail(u, *g), merton.tail(u, theta)])
        counts, actual, scores, error = brier(test, u, probs)
        saved_rows = [a for a in saved_tails if a["ticker"] == stock]
        for i, q in enumerate(LEVELS):
            a = saved_rows[i]
            assert_allclose([q, u[i], counts[i], actual[i], *probs[:, i]],
                            [float(a[k]) for k in ("level", "train_cutoff", "test_count", "test_rate",
                                                  "gbm_prob", "merton_prob")], atol=1e-12, rtol=0)
            bg, bm = scores[:, i]
            events.append(dict(stock=stock, percentile=round(q*100), cutoff_pct=100*u[i],
                               n=len(test), events=counts[i], observed_pct=100*actual[i],
                               gbm_pct=100*probs[0, i], merton_pct=100*probs[1, i],
                               gbm_brier=bg, merton_brier=bm, gbm_minus_merton=bg-bm,
                               max_identity_error=error[:, i].max()))

    # Phase 4's reader checks both frozen densities against Phase 3 before yielding them.
    audit = read("phase4_daily")
    for stock, days, test, _, old, new in inputs():
        diff = merton.logpdf(test, new) - merton.logpdf(test, old)
        prior = [a for a in audit if a["stock"] == stock]
        np.testing.assert_array_equal(days.astype(str), [a["date"] for a in prior])
        assert_allclose(diff, [float(a["change"]) for a in prior], atol=1e-12, rtol=0)
        ci.extend(intervals(stock, COMPARISONS[1], days, diff))
    return ci, events


def summarize(grid):
    """Use actual sampled rates below the reference, without inferring confidence limits."""
    summary = []
    for stock in ("TSLA", "GME"):
        for start, end in WINDOWS:
            period = f"{start}-{end}"
            rows = [r for r in grid if r["stock"] == stock and r["period"] == period]
            base = rows[0]
            x, y = np.array([[float(r["fixed_lambda"]), float(r["lr"])] for r in rows]).T
            keep = x[y <= REF]
            minima = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:]))+1
            trough = y.argmin()
            others = [f"{x[i]:.5g} (LR {y[i]:.4g})" for i in minima if i != trough]
            floor = np.array(["sigma" in r["selected_bounds"] for r in rows])
            companion = float(base["companion_lambda"])
            failed = sum(int(r["starts"])-int(r["converged"]) for r in rows)
            summary.append(dict(stock=stock, period=period, start=base["start"], end=base["end"],
                                n=base["n"], lambda_hat=base["lambda_hat"], minimum_at=x[trough],
                                minimum_lr=y[trough], first_grid_below_ref=keep.min(),
                                last_grid_below_ref=keep.max(), rate_span_factor=keep.max()/keep.min(),
                                crossings_3_84=np.count_nonzero(np.diff(y <= REF)),
                                companion_lambda=companion, lr_at_companion=y[x == companion].item(),
                                other_grid_minima=" / ".join(others) or "none",
                                scale_floor_points=floor.sum(), floor_below_ref=(floor & (y<=REF)).sum(),
                                free_converged=base["free_converged"], grid_points=len(rows),
                                fixed_starts=sum(int(r["starts"]) for r in rows), failed_starts=failed,
                                min_converged=min(int(r["converged"]) for r in rows),
                                interpretation=f"{keep.max()/keep.min():.2f}-fold span at LR <= 3.84"
                                               " (descriptive only, grid dependent)"))
    return summary


@plt.rc_context(STYLE)
def figure10(rows):
    fig = page("Uncertainty in mean daily log-likelihood gains", 6.35)
    fig.text(.055, .865, "Points show paired means. Lines show 95% moving-block bootstrap intervals.",
             fontsize=10.5, color=GRAY)
    for comparison, title, bottom, color, ticks in [
        (COMPARISONS[0], "Merton vs. GBM", .573, BLUE, [0, .15, .30, .45, .60]),
        (COMPARISONS[1], "Updated vs. older Merton", .193, RUST, [0, .035, .07, .105, .14])
    ]:
        ax = fig.add_axes([.15, bottom, .485, .208])
        ax.set(ylim=(-.52, 3.52), xlim=(-ticks[-1]*.08, ticks[-1]*1.02))
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks(range(3, -1, -1), STOCKS.keys())
        ax.tick_params(axis="y", length=0, pad=8)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.5)
        ax.axvline(0, color=INK, lw=.85)
        fig.text(.055, bottom+.23, title, weight="bold", fontsize=11.5)
        fig.text(.755, bottom+.23, "Mean", ha="right", fontsize=10)
        fig.text(.954, bottom+.23, "95% interval", ha="right", fontsize=10)
        for y, stock in zip(range(3, -1, -1), STOCKS):
            r, = [v for v in rows if v["stock"] == stock and v["comparison"] == comparison
                  and v["block_days"] == 5]
            m, lo, hi = (r[k] for k in ("mean_gain", "lower95", "upper95"))
            ax.hlines(y, lo, hi, lw=1.45, color=color)
            ax.vlines([lo, hi], y-.10, y+.10, lw=.9, color=color)
            ax.plot(m, y, "o", ms=5, color=color)
            for pos, val in [(.755, f"{m:.4f}"), (.954, f"[{lo:.4f}, {hi:.4f}]")]:
                ax.text((pos-.15)/.485, y, val.replace("-", "−"), va="center", ha="right",
                        transform=ax.get_yaxis_transform(), fontsize=10)
    fig.text(.39, .102, "Mean gain in log likelihood per day", ha="center")
    save(fig, ROOT/"figures/10_likelihood_intervals.png", 10,
         "Five-day blocks, 2,000 resamples. Scales differ. Positive values favor the first model.")


@plt.rc_context(STYLE)
def figure11(rows):
    fig = page("Brier scores for extreme daily returns", 6.4)
    ax = fig.add_axes([.244, .185, .296, .60])
    ax.set(ylim=(-.7, 13.8), xlim=(-.002, .078), yticks=[])
    ax.set_xticks([0, .025, .05, .075], ["0", "0.025", "0.050", "0.075"])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=.5)
    ax.set_xlabel("Brier score (lower is better)")
    cols = [.058, .167, .224, .673, .807, .953]
    for x, label in zip(cols, ("Stock", "Cutoff", "Days", "GBM", "Merton", "GBM − Merton")):
        fig.text(x, .807, label, ha="left" if x == cols[0] else "right", weight="bold", fontsize=9.5)
    for i, r in enumerate(rows):
        y = 13.1-i-.7*(i//3)
        a, b = r["gbm_brier"], r["merton_brier"]
        for m, v, marker, color, name in [(1, a, "s", BLUE, "GBM"), (-1, b, "D", RUST, "Merton")]:
            ax.plot(v, y+m*.13, marker, color=color, ms=4, label=name if i == 0 else None)
        values = [r["stock"] if i%3 == 0 else "", f'{r["percentile"]}th', str(r["events"]),
                  "<0.000001" if a < 1e-6 else f"{a:.6f}", f"{b:.6f}", f"{a-b:+.6f}"]
        for j, (x, label) in enumerate(zip(cols, values)):
            ax.text((x-.244)/.296, y, label.replace("-", "−"), transform=ax.get_yaxis_transform(),
                    va="center", ha="left" if j == 0 else "right", fontsize=9.6,
                    weight="bold" if j == 0 else "normal", color={3: BLUE, 4: RUST}.get(j, INK))
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .868),
               ncol=2, handlelength=1)
    save(fig, ROOT/"figures/11_brier_scores.png", 11,
         "Days count exceedances in 350 sessions. Positive differences favor Merton.")


def save_scores():
    ci, events = predictions()
    export("likelihood", [r for r in ci if r["block_days"] == 5])
    export("block_sensitivity", [r for r in ci if r["block_days"] != 5])
    export("brier", events)
    figure10(ci)
    figure11(events)


@plt.rc_context(STYLE)
def figure12(grid):
    from matplotlib.ticker import NullLocator

    fig = page("How precisely do returns identify the jump rate?", 7.05)
    fig.text(.055, .866, "Dots mark fitted rates. The dashed horizontal line at 3.84 is a descriptive reference.",
             color=GRAY, fontsize=10.5)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.115, right=.955, top=.76, bottom=.168, hspace=.56, wspace=.22)
    for i, periods in enumerate((WINDOWS[:2], WINDOWS[2:])):
        for j, stock in enumerate(("TSLA", "GME")):
            ax = axes[i, j]
            ax.set_title(f"{STOCKS[stock]}   ·   " + ("Two-year samples" if i == 0 else "Expanding samples"),
                         fontsize=11.4, loc="left", pad=23)
            ax.set(xscale="log", ylim=(-.75, 18), xlim=(.003, 10) if i == 0 else (.03, 3))
            ticks = [.01, .03, .1, .3, 1, 3, 10] if i == 0 else [.03, .1, .3, 1, 3]
            ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_yticks([0, 4, 8, 12, 16])
            ax.grid(axis="y", color=GRID, lw=.45)
            ax.axhline(REF, color=GRAY, lw=.85, ls=(0, (3, 3)))
            for (start, end), color, ls in zip(periods, (BLUE, RUST), ("-", (0, (5, 1.5)))):
                rows = [r for r in grid if r["stock"] == stock and r["period"] == f"{start}-{end}"]
                rate = float(rows[0]["lambda_hat"])
                x, y = np.array([[float(r["fixed_lambda"]), float(r["lr"])] for r in rows]).T
                ax.plot(x, y, lw=1.45, color=color, ls=ls, label=f"{start}–{end%100:02d}  ({rate:.3f})")
                ax.plot(rate, 0, "o", ms=4.8, color=color, zorder=4)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), borderaxespad=0, borderpad=0,
                      handlelength=1.6, columnspacing=1.2, handletextpad=.4, ncol=2, fontsize=8.9)
            if i == j == 0:
                ax.annotate("Volatility floor", xy=(4, .90), xytext=(.6, 8.1), color=INK, fontsize=9,
                            arrowprops=dict(arrowstyle="->", color=INK, lw=.65))
    fig.text(.028, .47, r"Twice the log-likelihood loss,  $2[\ell(\hat{\theta})-\ell_p(\lambda)]$",
             va="center", rotation=90)
    fig.text(.54, .101, r"Expected jumps per trading day,  $\lambda$  (log scale)", ha="center")
    save(fig, ROOT/"figures/12_intensity_profiles.png", 12,
         "Panels zoom in on low losses. Parentheses give fitted rates. The bottom row uses a narrower range.")


def main():
    save_scores()
    grid = profiles()
    export("profile_grid", grid)
    export("identifiability", summarize(grid))
    figure12(grid)


if __name__ == "__main__":
    main()
