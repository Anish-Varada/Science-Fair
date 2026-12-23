"""Where the frozen densities differ, and how often the test data land there."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import norm

from . import merton
from .data import CORE, SECTORS, GROUPS, split_returns
from .validation import REPS, SEED

REGIONS = ("central", "intermediate", "tails")


def advantage(x, g, t):
    """Log of the pointwise Merton to Gaussian density ratio."""
    return merton.logpdf(x, t) - norm.logpdf(x, *g)


def brackets(g, t, limit):
    """Partition the full domain until each interval excludes zero or is monotone.

    Each weighted component divided by GBM is exp(q), with q quadratic.
    Bound q and q' over each cell by Taylor expansion about its midpoint.
    Scaling all exponentials by a common positive factor keeps derivative signs.
    """
    lw, means, var = merton.components(*t)
    mu, sd = g
    curvature = 1/sd**2 - 1/var
    edges = np.linspace(-limit, limit, 513)
    left, right = edges[:-1], edges[1:]
    for _ in range(40):
        mid = ((left+right)/2)[:, None]
        h = ((right-left)/2)[:, None]
        q = lw + np.log(sd/np.sqrt(var)) + .5*((mid-mu)**2/sd**2 - (mid-means)**2/var)
        slope = (mid-mu)/sd**2 - (mid-means)/var
        radius = h*(abs(slope) + .5*h*abs(curvature))
        lower, upper = q-radius, q+radius
        scale = upper.max(axis=1, keepdims=True)
        lo, hi = np.exp(lower-scale), np.exp(upper-scale)
        low = logsumexp(lower, axis=1)
        high = logsumexp(upper, axis=1)
        possible = (low <= 1e-11) & (high >= -1e-11)
        a, b = slope-h*abs(curvature), slope+h*abs(curvature)
        rising = np.minimum(a*lo, a*hi).sum(axis=1) > 1e-9
        falling = np.maximum(b*lo, b*hi).sum(axis=1) < -1e-9
        simple = possible & (rising | falling)
        for l, r in zip(left[simple], right[simple]):
            if np.prod(np.sign(advantage(np.array([l, r]), g, t))) <= 0:
                yield l, r
        unresolved = possible & ~simple
        if not unresolved.any():
            return
        l, r, m = left[unresolved], right[unresolved], mid[unresolved, 0]
        if len(l) > 10000:
            break
        left, right = np.r_[l, m], np.r_[m, r]
    raise ArithmeticError("Unresolved crossing or tangency. Inspect the fitted pair.")


def crossings(g, t, limit):
    """Refine isolated roots, then independently confirm both grid counts and signs."""
    def solve(pairs):
        return np.unique([brentq(advantage, l, r, args=(g, t), xtol=1e-14)
                          for l, r in pairs])

    roots = solve(brackets(g, t, limit))
    for n in (4096, 16384):
        grid = np.linspace(-limit, limit, n+1)
        y = advantage(grid, g, t)
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite log ratio")
        nz = np.flatnonzero(y)
        i = np.flatnonzero(np.diff(np.signbit(y[nz])))
        check = solve(zip(grid[nz[i]], grid[nz[i+1]]))
        assert_allclose(roots, check, atol=1e-10, rtol=0)
    assert_allclose(advantage(roots, g, t), 0, atol=1e-9, rtol=0)
    edges = np.r_[-limit, roots, limit]
    signs = np.sign(advantage((edges[1:]+edges[:-1])/2, g, t))
    assert_array_equal(signs[:-1], -signs[1:])
    return roots, "".join("M" if sign > 0 else "G" for sign in signs)


def classify(test, roots, d):
    """Assign exact boundaries to the interval on their right, retaining their scores."""
    if len(roots) != 4 or not np.all(np.diff(roots) > 0):
        raise ValueError(f"Investigate unexpected crossing structure {roots}")
    codes = np.array([2, 1, 0, 1, 2])[np.searchsorted(roots, test, side="right")]
    assert_allclose(d[np.isin(test, roots)], 0, atol=1e-9)
    if not np.isfinite(d).all() or np.any(np.where(codes == 1, -d, d) < -1e-9):
        raise ArithmeticError("Region and score disagree")
    return codes


def metrics(mask, d):
    """The overall denominator includes days outside the selected region."""
    n = int(mask.sum())
    total = d[mask].sum()
    return dict(count=n, pct=100*n/d.size, gain=total, daily=total/d.size,
                within=total/n if n else "")


def contributions(label, sums):
    """Pooled sums and fractions. Each stock has exactly 350 test dates."""
    c, i, t = sums
    gross = c+t
    return dict(group=label, central=c, intermediate=i, tails=t, net=c+i+t,
                center_share=c/gross if gross > 1e-10 else "",
                offset_share=-i/gross if gross > 1e-10 else "",
                without_center=i+t, without_tails=c+i)


def uncertainty(label, by_date, draws):
    """Resample all regions together. Form differences inside each replicate."""
    for length, idx in draws.items():
        boot = by_date[idx].mean(axis=1)
        values = np.vstack((by_date.mean(axis=0), boot))
        c, i, t = values.T
        share = np.divide(c, c+t, out=np.full_like(c, np.nan), where=c+t > 1e-10)
        metrics_by_draw = dict(central=c, intermediate=i, tails=t, center_minus_tails=c-t,
                               without_center=i+t, without_tails=c+i, net=c+i+t, center_share=share)
        for key, col in metrics_by_draw.items():
            sample = col[1:][np.isfinite(col[1:])]
            lo, hi = np.quantile(sample, [.025, .975]) if len(sample) else ("", "")
            yield dict(group=label, block_days=length, seed=SEED, replicates=REPS,
                       metric=key, estimate=col[0] if np.isfinite(col[0]) else "",
                       valid=len(sample), low=lo, high=hi)


def influence_summary(daily, names):
    """Compare concentrations of absolute gains or losses within each region."""
    influence = []
    for k, region in enumerate(REGIONS):
        values = daily[:, :, k]
        ordered = np.sort(abs(values.ravel()))[::-1]
        stock = abs(values.sum(axis=1))
        j = stock.argmax()
        denom = ordered.sum()
        influence.append(dict(region=region, top_stock=names[j],
                              stock_share=stock[j]/denom if denom else "",
                              **{f"top_{n}_share": ordered[:n].sum()/denom if denom else ""
                                 for n in (1, 5, 10, 20)}))
    return influence


def partition(panel, scores):
    """Return aligned stock-by-date arrays and one mask per density region."""
    names = list(CORE)
    masks, events, gains = [], [], []
    for s in names:
        _, parts, _, daily, roots = scores[s]
        _, test, u = split_returns(panel[s])
        if parts["regions_left_to_right"] != "MGMGM":
            raise ValueError(f"Unexpected signs for {s}: {parts}")
        codes = classify(test, roots, daily[:, 0])
        masks.append(codes[:, None] == np.arange(3))
        events.append(abs(test) > u[0])
        gains.append(daily[:, 0])
    d, mask, extreme = np.array(gains), np.array(masks), np.array(events)
    daily = d[:, :, None]*mask
    assert_array_equal(mask.sum(axis=2), np.ones_like(d))
    assert_allclose(daily.sum(axis=2), d, rtol=0, atol=1e-12)
    return d, mask, extreme, daily


def regional_analysis(panel, manifest, scores, draws, export):
    """Cross the sign regions with the frozen training cutoff and audit both margins."""
    names = list(CORE)
    d, mask, extreme, daily = partition(panel, scores)
    totals = daily.sum(axis=1)
    stocks, regions, cells, groups, ci = [], [], [], [], []
    for j, s in enumerate(names):
        stocks.append(contributions(s, totals[j]))
        assert_allclose(totals[j].sum(), scores[s][0]["total_gain"], atol=1e-10, rtol=0)

    membership = {"All": names, **{k: v.split() for k, (_, v) in SECTORS.items()}}
    for level in GROUPS:
        membership[level] = [r["stock"] for r in manifest
                             if r["role"] == "core" and r["volatility"] == level]
    for key, members in {**{s: [s] for s in names}, **membership}.items():
        ix = [names.index(s) for s in members]
        for k, region in enumerate(REGIONS):
            selection = mask[ix, :, k]
            regions.append(dict(group=key, region=region, **metrics(selection, d[ix])))
            for flag, category in enumerate(("ordinary", "extreme")):
                cell = selection & (extreme[ix] == flag)
                cells.append(dict(group=key, region=region, category=category, **metrics(cell, d[ix])))
            assert_allclose(sum(r["gain"] for r in cells[-2:]), regions[-1]["gain"], atol=1e-10, rtol=0)
        for category in ("ordinary", "extreme"):
            observed = sum(r["gain"] for r in cells[-6:] if r["category"] == category)
            baseline = sum(scores[s][1][category+"_sum"] for s in members)
            assert_allclose(observed, baseline, atol=1e-10, rtol=0)
        if key not in membership:
            continue
        c, i, t = totals[ix].T
        ratios = [stocks[j]["center_share"] for j in ix if stocks[j]["center_share"] != ""]
        groups.append(dict(**contributions(key, totals[ix].sum(axis=0)), stocks=len(ix),
                           stock_mean_share=np.mean(ratios) if ratios else "", ratios=len(ratios),
                           center_gt_tails=int(sum(c > t)), wins_no_center=int(sum(i+t > 0)),
                           wins_no_tails=int(sum(c+i > 0))))
        ci.extend(uncertainty(key, daily[ix].mean(axis=0), draws))

    influence = influence_summary(daily, names)
    omitted = [contributions(s, totals.sum(axis=0)-totals[j]) for j, s in enumerate(names)]
    for name, rows in [("tables/regions", regions), ("tables/cross_tab", cells),
                       ("tables/region_groups", groups), ("tables/region_stocks", stocks),
                       ("supplementary/region_intervals", ci), ("supplementary/influence", influence),
                       ("supplementary/region_omissions", omitted)]:
        export(name, rows)
