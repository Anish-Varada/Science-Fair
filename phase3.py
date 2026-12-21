"""Compare nonoverlapping Merton fits and frozen 2026 forecasts on a common calendar."""

import numpy as np
from scipy.stats import norm

from main import ROOT, write_table
from src import gbm, merton
from src.data import LEVELS, STOCKS, load_panel
from src.figures import BLUE, GRAY, GRID, INK, RUST, STYLE, page, plt, save

PERIODS = ((2020, 2021), (2022, 2023), (2024, 2025))
ENDS = (2023, 2025)
MODELS = ("GBM", "Merton")


def fit_merton(stock, start, end, train):
    """Use the existing eight starts, zero-rate candidate and fixed-rate profiles."""
    theta, runs, profiles = merton.fit(train)
    m, sigma, rate, mu_j, sigma_j = theta
    ll = merton.logpdf(train, theta).sum()
    if not np.isfinite([*theta, ll]).all():
        raise ValueError(f"Nonfinite estimate for {stock} {start}-{end}")
    # Bounds in src/merton.py are relative to the training standard deviation.
    scale = train.std()
    near = []
    if sigma <= 1.01 * .01 * scale:
        near.append("sigma floor")
    if sigma_j <= 1.01 * .0001 * scale:
        near.append("sigma_J floor")
    if rate == 0:
        near.append("GBM limit")
    elif rate <= 1.01e-7 or rate >= .99 * 10:
        near.append("lambda bound")
    converged = [v for ok, v, _ in runs if ok and np.isfinite(v)]
    diagnostic = dict(stock=stock, period=f"{start}-{end}", n=len(train),
                      train_log_likelihood=ll, starts=len(runs), converged=len(converged),
                      within_1e_6_of_best=sum(abs(v - ll) <= 1e-6 for v in converged),
                      near_bound=", ".join(near) or "none")
    for ok, value, params in profiles:
        multiple = round(100 * params[2] / rate)
        diagnostic[f"ll_loss_lambda_{multiple}pct"] = ll - value if ok and np.isfinite(value) else ""
    # Variances in squared percentage points. The likelihood always uses decimals.
    brownian = (100 * sigma)**2
    jump = rate * ((100 * mu_j)**2 + (100 * sigma_j)**2)
    estimates = dict(m_pct=100*m, sigma_pct=100*sigma, lambda_per_day=rate,
                     mu_J_pct=100*mu_j, sigma_J_pct=100*sigma_j,
                     brownian_var_pct2=brownian, jump_var_pct2=jump,
                     predicted_sd_pct=np.sqrt(brownian + jump))
    return theta, estimates, diagnostic


def experiment(dates, panel):
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    testing = years == 2026
    test_dates = dates[testing]
    periods, scores, tails, diagnostics = [], [], [], []
    for stock, returns in panel.items():
        test = returns[testing]
        reference = returns[(years >= 2020) & (years <= 2023)]
        cutoffs = np.quantile(abs(reference), LEVELS)
        counts = (abs(test[:, None]) > cutoffs).sum(axis=0)
        above90 = abs(test) > cutoffs[0]

        for start, end in PERIODS:
            train = returns[(years >= start) & (years <= end)]
            theta, estimates, check = fit_merton(stock, start, end, train)
            diagnostics.append(check)
            # Retrospective comparisons of shapes only. Cutoffs never enter the fit.
            probabilities = merton.tail(cutoffs, theta)
            periods.append(dict(stock=stock, period=check["period"], n=len(train), **estimates,
                                train_log_likelihood=check["train_log_likelihood"],
                                converged_starts=check["converged"], near_bound=check["near_bound"],
                                **{f"ref{q:.0f}_prob_pct": 100*p
                                   for q, p in zip(100*LEVELS, probabilities)}))

        for end in ENDS:
            train = returns[(years >= 2020) & (years <= end)]
            g = gbm.fit(train)
            theta, estimates, check = fit_merton(stock, 2020, end, train)
            diagnostics.append(check)
            gaussian = dict(m_pct=100*g[0], sigma_pct=100*g[1], predicted_sd_pct=100*g[1])
            for model, params, logp, probs in (
                ("GBM", gaussian, norm.logpdf(test, *g), gbm.tail(cutoffs, *g)),
                ("Merton", estimates, merton.logpdf(test, theta), merton.tail(cutoffs, theta)),
            ):
                if not np.isfinite(logp).all() or not np.all((0 <= probs) & (probs <= 1)):
                    raise ValueError(f"Invalid test results for {stock} {model} {end}")
                key = dict(stock=stock, model=model, through=end)
                scores.append(dict(**key, nll_2026=-logp.mean(), train_n=len(train),
                                   test_n=len(test), test_start=test_dates[0], test_end=test_dates[-1],
                                   test_ll_at_or_below90=logp[~above90].sum(),
                                   test_ll_above90=logp[above90].sum(),
                                   test_sd_pct=100*test.std(), **params))
                for level, u, count, p in zip(LEVELS, cutoffs, counts, probs):
                    actual = count / len(test)
                    tails.append(dict(**key, percentile=round(100*level), cutoff_pct=100*u,
                                      test_n=len(test), count=count, actual_pct=100*actual,
                                      predicted_pct=100*p, absolute_error_pp=100*abs(p-actual)))
    for rows in (scores, tails):
        rows.sort(key=lambda r: (list(panel).index(r["stock"]), r["model"], r["through"]))
    return periods, scores, tails, diagnostics


def export(name, rows):
    # Keep the extra Merton columns blank for GBM, including the jump parameters.
    fields = list(dict.fromkeys(key for row in rows for key in row))
    write_table(f"phase3_{name}.csv", fields, [[row.get(k, "") for k in fields] for row in rows])


@plt.rc_context(STYLE)
def figure6(periods):
    fig = page("Parameter stability across time", 7.25)
    axes = fig.subplots(4, 3, sharex=True, sharey="col")
    fig.subplots_adjust(left=.15, right=.965, bottom=.165, top=.805, hspace=.39, wspace=.25)
    specs = [("sigma_pct", r"Brownian volatility, $\sigma$", "Daily %", BLUE, [0, 2, 4]),
             ("lambda_per_day", r"Jump intensity, $\lambda$", "Expected jumps per day", INK, [0, 1, 2]),
             ("sigma_J_pct", r"Jump-size volatility, $\sigma_J$", "% per jump", RUST, [0, 10, 20])]
    for col, (field, title, units, color, ticks) in enumerate(specs):
        ax = axes[0, col]
        ax.text(.5, 1.42, title, transform=ax.transAxes, ha="center", fontsize=11.3)
        ax.text(.5, 1.19, units, transform=ax.transAxes, ha="center", fontsize=9.5, color=GRAY)
        for row, stock in enumerate(STOCKS):
            ax = axes[row, col]
            y = [r[field] for r in periods if r["stock"] == stock]
            ax.set_yticks(ticks)
            ax.set(xlim=(-.28, 2.28), ylim=(0, [5.7, 2.3, 29][col]))
            ax.set_xticks(range(3), ["2020–21", "2022–23", "2024–25"])
            ax.tick_params(axis="x", length=0, pad=7, labelsize=8.5)
            ax.tick_params(axis="y", length=0, labelsize=8.5, colors=GRAY)
            ax.spines["left"].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=.5)
            ax.plot(range(3), y, color=color, lw=1.3, marker="o", ms=4.2, clip_on=False, zorder=3)
            for k, v in enumerate(y):
                dx = (-6, 0, 6)[k] if col == 1 else 0
                ax.annotate(f"{v:.3f}" if col == 1 else f"{v:.2f}", (k, v),
                            xytext=(dx, 6), textcoords="offset points", ha="center",
                            color=color, fontsize=9, bbox=dict(fc="white", ec="none", pad=.35))
            if col == 0:
                ax.text(-.29, .5, stock, transform=ax.transAxes, ha="right", va="center",
                        fontsize=10.5, weight="bold")
    fig.text(.55, .098, "Two-year estimation period", ha="center")
    save(fig, ROOT / "figures/06_parameter_stability.png", 6,
         "Scales are shared within columns. The model infers jump rates from daily returns.")


@plt.rc_context(STYLE)
def figure7(scores):
    fig = page("Effect of parameter updating on 2026 predictions", 5.45)
    ax = fig.add_axes([.515, .22, .32, .55])
    ax.set(xlim=(-.012, .13), ylim=(-.6, 9.1))
    ax.set_xticks([0, .04, .08, .12], ["0", "0.04", "0.08", "0.12"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=.5)
    ax.axvline(0, color=GRAY, lw=.75)
    for x, label, align in [(.055, "Stock", "left"), (.17, "Model", "left"),
                            (.365, "2023", "right"), (.48, "2025", "right"),
                            (.675, "Reduction in mean NLL", "center"), (.945, "Change", "right")]:
        fig.text(x, .795, label, ha=align, fontsize=10, weight="bold")
    fig.text(.055, .858, "Mean test NLL by final training year. Lower scores are better.",
             color=GRAY, fontsize=11)
    lookup = {(r["stock"], r["model"], r["through"]): r["nll_2026"] for r in scores}
    for i, stock in enumerate(STOCKS):
        for j, (model, color) in enumerate(zip(MODELS, (BLUE, RUST))):
            y = 8.45 - i * 2.5 - j
            old, new = (lookup[stock, model, year] for year in ENDS)
            gain = old - new
            ax.hlines(y, 0, gain, lw=1.7, color=color)
            ax.plot(gain, y, "o" if j == 0 else "D", ms=5, color=color)
            fy = (ax.transData - fig.transFigure).transform((0, y))[1]
            if j == 0:
                fig.text(.055, fy, stock, va="center", fontsize=10.5, weight="bold")
            fig.text(.17, fy, model, va="center", color=color, fontsize=10.5)
            for x, val in [(.365, old), (.48, new), (.945, gain)]:
                fig.text(x, fy, f"{val:+.4f}".replace("-", "−"), ha="right", va="center",
                         fontsize=10.5, color=color if x == .945 else INK)
    fig.text(.675, .121, "Improvement  (2023 NLL − 2025 NLL)", ha="center", fontsize=10)
    save(fig, ROOT / "figures/07_parameter_updating.png", 7,
         "Positive values favor updating. All forecasts use the same 243 trading days in 2026.")


def main():
    periods, scores, tails, diagnostics = experiment(*load_panel())
    export("parameters", periods)
    export("performance", scores)
    export("extremes", tails)
    export("diagnostics", diagnostics)
    figure6(periods)
    figure7(scores)
    print(f"{len(periods)} period fits, {len(scores)} test scores and {len(tails)} tail comparisons.")
    for row in diagnostics:
        if row["near_bound"] != "none" or row["within_1e_6_of_best"] != row["starts"]:
            print(row["stock"], row["period"], "near bound:", row["near_bound"],
                  "starts at best:", row["within_1e_6_of_best"], "/", row["starts"])


if __name__ == "__main__":
    main()
