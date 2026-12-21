"""Merton sensitivities and straight-path attribution from frozen Phase 3 estimates."""

import csv

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import gammaln, logsumexp, ndtr, roots_legendre

from main import PARAMS, ROOT, write_table
from src import merton
from src.data import LEVELS, load_panel
from src.figures import BLUE, GRAY, GRID, INK, RUST, STYLE, page, plt, save


def tail_gradient(u, theta):
    """Gradient in raw (m, sigma, lambda, mu_J, sigma_J) units, last axis."""
    _, sigma, _, mu_j, sigma_j = theta
    log_w, means, var = merton.components(*theta)
    k = np.arange(len(var))
    u = np.asarray(u)[..., None]
    if np.any(u < 0):
        raise ValueError("Absolute-return cutoffs must be nonnegative")
    sd = np.sqrt(var)
    left, right = (-u - means) / sd, (means - u) / sd
    pl = np.exp(-.5 * left**2) / np.sqrt(2*np.pi)
    pr = np.exp(-.5 * right**2) / np.sqrt(2*np.pi)
    da = (pr - pl) / sd
    twice_dv = -(left * pl + right * pr) / var
    # Poisson shift identity avoids dividing by lambda and gives its right derivative at 0.
    next_sd = np.sqrt(var + sigma_j**2)
    next_mean = means + mu_j
    next_tail = ndtr((-u - next_mean) / next_sd) + ndtr((next_mean - u) / next_sd)
    drate = next_tail - (ndtr(left) + ndtr(right))
    weights = np.exp(log_w)
    return np.stack([term @ weights for term in
                     (da, sigma * twice_dv, drate, k * da, k * sigma_j * twice_dv)], axis=-1)


def log_gradient(r, theta, k=None):
    """Per-return score in natural coordinates, using posterior component weights."""
    m, sigma, rate, mu_j, sigma_j = theta
    if rate <= 0:
        raise ValueError("The interior log-density score requires a positive jump rate")
    if k is None:
        log_w, means, var = merton.components(*theta)
        k = np.arange(len(var))
    else:
        log_w = k * np.log(rate) - rate - gammaln(k + 1)
        means, var = m + k * mu_j, sigma**2 + k * sigma_j**2
    z = np.asarray(r)[..., None] - means
    terms = log_w - .5 * (np.log(2*np.pi*var) + z**2 / var)
    post = np.exp(terms - logsumexp(terms, axis=-1, keepdims=True))
    da = post * z / var
    twice_dv = post * (z**2 / var - 1) / var
    return np.stack([term.sum(axis=-1) for term in
                     (da, sigma * twice_dv, post * (k / rate - 1), k * da,
                      k * sigma_j * twice_dv)], axis=-1)


def path_contributions(test, u, old, new, order):
    """Gauss–Legendre integration in the original parameters, not optimizer coordinates."""
    step = new - old
    nodes, weights = roots_legendre(order)
    likelihood = np.zeros((len(test), 5))
    probability = np.zeros((len(u), 5))
    # The maximum rate gives a common support meeting the original 1e-14
    # omitted-mass rule everywhere. A moving upper index creates small jumps.
    maximum = max((old, new), key=lambda t: t[2])
    k = np.arange(len(merton.components(*maximum)[0]))
    for s, w in zip((nodes + 1) / 2, weights / 2):
        theta = old + s * step
        likelihood += w * log_gradient(test, theta, k)
        probability += w * tail_gradient(u, theta)
    return likelihood * step, probability * step


def phase3_rows(name):
    with (ROOT / "results" / f"phase3_{name}.csv").open(newline="") as file:
        return [r for r in csv.DictReader(file) if r["model"] == "Merton"]


def inputs():
    """Read the two fits and audit the same dates, scores, cutoffs and counts as Phase 3."""
    scores = phase3_rows("performance")
    tails = phase3_rows("extremes")
    dates, panel = load_panel()
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    testing = years == 2026
    days = dates[testing]
    fields = ("m_pct", "sigma_pct", "lambda_per_day", "mu_J_pct", "sigma_J_pct")
    for stock, r in panel.items():
        test = r[testing]
        u = np.quantile(abs(r[years <= 2023]), LEVELS)
        fits = []
        for year in (2023, 2025):
            row, = [a for a in scores if a["stock"] == stock and int(a["through"]) == year]
            train = r[years <= year]
            if (str(days[0]), str(days[-1]), len(days), len(train)) != (
                    row["test_start"], row["test_end"], int(row["test_n"]), int(row["train_n"])):
                raise ValueError(f"Phase 3 sample mismatch for {stock}, {year}")
            theta = np.array([float(row[key]) for key in fields]) / [100, 100, 1, 100, 100]
            fits.append(theta)
            subset = sorted((a for a in tails if a["stock"] == stock and int(a["through"]) == year),
                            key=lambda a: int(a["percentile"]))
            assert_allclose([int(a["percentile"]) for a in subset], 100*LEVELS)
            assert_allclose([float(a["cutoff_pct"]) for a in subset], 100*u, atol=1e-12, rtol=0)
            assert_allclose([int(a["count"]) for a in subset], (abs(test[:, None]) > u).sum(0))
            assert_allclose([float(a["predicted_pct"]) for a in subset], 100*merton.tail(u, theta),
                            atol=1e-11, rtol=0)
            lp = merton.logpdf(test, theta)
            above = abs(test) > u[0]
            assert_allclose([-lp.mean(), lp[~above].sum(), lp[above].sum()],
                            [float(row[k]) for k in ("nll_2026", "test_ll_at_or_below90",
                                                     "test_ll_above90")], atol=1e-10, rtol=0)
        # Check both endpoints against the stricter floors. The whole segment is then valid.
        scale = max(r[years <= end].std() for end in (2023, 2025))
        for _, sd, rate, _, jsd in fits:
            if not (sd >= .01*scale and jsd >= .0001*scale and 1e-7 <= rate <= 10):
                raise ValueError(f"Path outside MLE bounds for {stock}")
        yield stock, days, test, u, *fits


def columns(prefix, values):
    return {prefix + name: v for name, v in zip(PARAMS, values, strict=True)}


def experiment():
    sensitivity, groups, attribution, daily = [], [], [], []
    for stock, days, test, u, old, new in inputs():
        change = new - old
        p0, p1 = merton.tail(u, old), merton.tail(u, new)
        g0, g1 = tail_gradient(u, old), tail_gradient(u, new)
        linear = g0 * change
        exact = p1 - p0
        log0, log1 = merton.logpdf(test, old), merton.logpdf(test, new)
        gain = log1 - log0
        coarse, coarse_tail = path_contributions(test, u, old, new, 32)
        parts, tail_parts = path_contributions(test, u, old, new, 64)
        residual = parts.sum(1) - gain
        assert_allclose(parts, coarse, atol=1e-10, rtol=0)
        assert_allclose(tail_parts, coarse_tail, atol=1e-11, rtol=0)
        assert_allclose(parts.sum(1), gain, atol=1e-10, rtol=0)
        assert_allclose(tail_parts.sum(1), exact, atol=1e-11, rtol=0)

        for i, q in enumerate(LEVELS):
            approx = linear[i].sum()
            row = dict(stock=stock, percentile=round(q*100), cutoff_pct=100*u[i],
                       old_pct=100*p0[i], updated_pct=100*p1[i], exact_pp=100*exact[i],
                       first_order_pp=100*approx, error_pp=100*(approx-exact[i]),
                       abs_error_pp=100*abs(approx-exact[i]))
            for fraction in (.1, .5):
                actual = merton.tail(u[i], old + fraction*change) - p0[i]
                row[f"abs_error_pp_at_{round(fraction*100)}pct_step"] = 100*abs(fraction*approx-actual)
            row.update(columns("delta_", change))
            row.update(columns("gradient_old_", g0[i]))
            row.update(columns("gradient_updated_", g1[i]))
            row.update(columns("linear_pp_", 100*linear[i]))
            row.update(columns("path_pp_", 100*tail_parts[i]))
            row["path_residual_pp"] = 100*(tail_parts[i].sum()-exact[i])
            sensitivity.append(row)

        extreme = abs(test) > u[0]
        summary = dict(stock=stock, cutoff90_pct=100*u[0], n=len(test),
                       total_ll_change=gain.sum(), mean_ll_change=gain.mean())
        for group, mask, log_mass in [("ordinary", ~extreme, np.log1p(-p1[0])-np.log1p(-p0[0])),
                                      ("extreme", extreme, np.log(p1[0])-np.log(p0[0]))]:
            n = mask.sum()
            total = gain[mask].sum()
            summary.update({f"{group}_n": n, f"{group}_ll_change": total,
                            f"{group}_mean": total/n, f"{group}_mass_change": n*log_mass,
                            f"{group}_conditional_change": total-n*log_mass})
            sums = parts[mask].sum(0)
            assert_allclose(sums.sum(), total, atol=1e-9, rtol=0)
            attribution.append(dict(stock=stock, group=group, n=n, **columns("sum_", sums),
                                    direct_ll_change=total, reconstruction_error=sums.sum()-total,
                                    **columns("mean_", sums/n), direct_mean=total/n,
                                    max_day_abs_error=max(abs(residual[mask])),
                                    max_component_32_vs_64=np.max(abs(parts[mask]-coarse[mask]))))
        split = summary["ordinary_ll_change"] + summary["extreme_ll_change"]
        summary["split_residual"] = split - gain.sum()
        assert_allclose(split, gain.sum(), atol=1e-11, rtol=0)
        groups.append(summary)
        for j, day in enumerate(days):
            daily.append(dict(stock=stock, date=day, log_return=test[j],
                              group="extreme" if extreme[j] else "ordinary",
                              old_log_density=log0[j], updated_log_density=log1[j],
                              change=gain[j], **columns("C_", parts[j]),
                              reconstruction_error=residual[j]))
    return sensitivity, groups, attribution, daily


def export(name, rows):
    header = list(rows[0])
    write_table(f"phase4_{name}.csv", header, [[r[k] for k in header] for r in rows])


@plt.rc_context(STYLE)
def figure8(rows):
    fig = page("Changes in extreme-return probability after updating", 6.1)
    ax = fig.add_axes([.265, .195, .45, .585])
    ax.set(xlim=(-2.35, 4.3), ylim=(-.7, 13.8), yticks=[], xticks=range(-2, 5))
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=GRAY, lw=.8)
    ax.grid(axis="x", color=GRID, lw=.5)
    ax.set_xlabel("Change in probability (percentage points)")
    xcols = [-.46, -.105, 1.23, 1.52]
    for x, name in zip(xcols, ["Stock", "Cutoff", "Exact", "First order"]):
        ax.text(x, 1.035, name, ha="left" if x == xcols[0] else "right",
                transform=ax.transAxes, fontsize=10, weight="bold")
    for i, row in enumerate(rows):
        y = 13.1 - i - .7*(i//3)
        pos = ax.get_yaxis_transform()
        if i % 3 == 0:
            ax.text(xcols[0], y, row["stock"], transform=pos, weight="bold", va="center")
        ax.text(xcols[1], y, f'{row["percentile"]}th', transform=pos, ha="right", va="center")
        a, b = row["exact_pp"], row["first_order_pp"]
        ax.hlines(y, min(a, b), max(a, b), color=GRAY, lw=.85)
        for value, x, color, marker, label in [(a, xcols[2], BLUE, "o", "Exact change"),
                                                (b, xcols[3], RUST, "D", "First-order estimate")]:
            ax.plot(value, y, marker=marker, color=color, ls="none", ms=5 if marker=="o" else 6,
                    mfc=color if marker=="o" else "none", mew=1, label=label if i == 0 else None)
            ax.text(x, y, f"{value:+.3f}".replace("-", "−"), transform=pos,
                    color=color, ha="right", va="center", fontsize=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .865),
               ncol=2, handlelength=1)
    save(fig, ROOT / "figures/08_tail_sensitivity.png", 8,
         "Cutoffs use 2020–23 returns. A pair straddling zero means the approximation reversed the sign.")


@plt.rc_context(STYLE)
def figure9(rows):
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("contributions", [RUST, "#fcfbfa", BLUE])
    fig = page("Parameter contributions to 2026 log-likelihood changes", 6.45)
    fig.text(.055, .863, "Mean contribution per day within each group. Blue indicates a gain and rust a loss.",
             color=GRAY, fontsize=10.5)
    for group, bottom, limit in [("ordinary", .542, .16), ("extreme", .155, 1.)]:
        subset = [r for r in rows if r["group"] == group]
        values = np.array([[r["mean_"+k] for k in PARAMS] for r in subset])
        if np.max(abs(values)) > limit:
            raise ValueError(f"Increase the {group} color scale")
        ax = fig.add_axes([.205, bottom, .60, .216])
        im = ax.imshow(values, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
        ax.set_yticks(range(4), [f'{r["stock"]}   ({r["n"]})' for r in subset])
        ax.set_xticks(range(5), [r"$m$", r"$\sigma$", r"$\lambda$", r"$\mu_J$", r"$\sigma_J$"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=6)
        ax.tick_params(axis="x", labelsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(-.25, 1.19, group.capitalize()+" days", transform=ax.transAxes,
                fontsize=11, weight="bold")
        ax.text(1.14, 1.11, "Net change", transform=ax.transAxes, ha="center", fontsize=10)
        for i, row in enumerate(subset):
            for j, value in enumerate(values[i]):
                label = f"{value:+.4f}" if abs(value) >= .00005 else f"{value:+.5f}"
                ax.text(j, i, label.replace("-", "−"), ha="center", va="center", fontsize=10,
                        color="white" if abs(value) > .61 * limit else INK)
            ax.text(1.14, i, f'{row["direct_mean"]:+.4f}'.replace("-", "−"),
                    transform=ax.get_yaxis_transform(), ha="center", va="center", weight="bold", fontsize=10)
        key = fig.add_axes([.39, bottom-.042, .23, .012])
        bar = fig.colorbar(im, cax=key, orientation="horizontal", ticks=[-limit, 0, limit])
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=8.5, pad=2)
    save(fig, ROOT / "figures/09_likelihood_attribution.png", 9,
         "Group counts appear in parentheses. Each panel has its own color scale centered at zero.")


def main():
    sensitivity, groups, attribution, daily = experiment()
    for name, rows in [("sensitivity", sensitivity), ("likelihood", groups),
                       ("attribution", attribution), ("daily", daily)]:
        export(name, rows)
    figure8(sensitivity)
    figure9(attribution)
    for rows, key in [(groups, "split_residual"), (daily, "reconstruction_error"),
                      (attribution, "reconstruction_error"), (attribution, "max_component_32_vs_64"),
                      (sensitivity, "path_residual_pp")]:
        print(f"{len(rows):3} rows   max |{key}| = {max(abs(r[key]) for r in rows):.3g}")


if __name__ == "__main__":
    main()
