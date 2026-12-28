"""Held-out log scores, threshold forecasts and group summaries."""

import csv
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

from . import gbm, merton
from .data import CORE, GROUPS, LEVELS, ROOT, SECTORS, classify, digest, panel, split_returns
from .validation import BLOCKS, block_indices, intervals
from .decomposition import advantage, crossings, partition, regional_analysis
from .magnitude import magnitude_analysis

PARAMS = ["m", "sigma", "lambda", "mu_J", "sigma_J"]
OUT = ROOT / "results"


def read(name):
    """Read a table relative to results/."""
    with (OUT / (name + ".csv")).open(newline="") as file:
        return list(csv.DictReader(file))


def export(name, rows):
    """Keep full floating-point precision and blank undefined means."""
    with (OUT / (name + ".csv")).open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fitted(training):
    """Verify the frozen fit against the training data and archived starts. Never optimize."""
    for line in (ROOT / "data/estimation.sha256").read_text().splitlines():
        expected, name = line.split()
        if digest(ROOT / name) != expected:
            raise ValueError(f"Changed estimation input {name}")
    with (ROOT / "data/fits.csv").open() as file:
        saved = {a["stock"]: a for a in csv.DictReader(file)}
    attempts = read("supplementary/optimization")
    models = {}
    for s, x in training.items():
        if len(x) != 1400:
            raise ValueError(f"Unexpected training window for {s}")
        row = saved[s]
        g = float(row["gbm_m"]), float(row["gbm_sigma"])
        t = np.array([float(row[k]) for k in PARAMS])
        assert_allclose(g, [x.mean(), x.std()], atol=1e-14, rtol=0)
        free = [a for a in attempts if a["ticker"] == s and a["search"] == "free"
                and str(a["converged"]) == "True"]
        ll = merton.logpdf(x, t).sum()
        assert_allclose(ll, max([norm.logpdf(x, *g).sum()]+[float(a["train_log_likelihood"])
                                                         for a in free]), atol=1e-8, rtol=0)
        models[s] = (g, t, len(free), ll)
    return models


def score_split(x, g, theta, cutoff, pg, pm):
    """Per-day Bernoulli and within-region log scores, Merton minus GBM."""
    event = abs(x) > cutoff
    lg = np.where(event, np.log(pg), np.log1p(-pg))
    lm = np.where(event, np.log(pm), np.log1p(-pm))
    conditional = (merton.logpdf(x, theta)-lm) - (norm.logpdf(x, *g)-lg)
    return lm-lg, conditional


def winner(value):
    return "Merton" if value > 0 else "GBM" if value < 0 else "tie"


def evaluate(s, x, model):
    """Compare both trained densities and partition each score at fixed thresholds."""
    g, t, converged, ll = model
    _, test, u = split_returns(x)
    ng, nm = -norm.logpdf(test, *g).mean(), -merton.logpdf(test, t).mean()
    d = advantage(test, g, t)
    assert_allclose(d.mean(), ng-nm, atol=1e-12, rtol=5e-15)
    perf = dict(stock=s, n=len(test), gbm_nll=ng, merton_nll=nm, mean_gain=d.mean(),
                total_gain=d.sum(), winner=winner(d.mean()), gbm_m=g[0], gbm_sigma=g[1],
                **dict(zip(PARAMS, t)), converged_of_8=converged, train_log_likelihood=ll)
    e = abs(test) > u[0]
    daily = np.column_stack([d, d*~e, d*e])
    assert_allclose(daily[:, 1:].sum(), d.sum(), atol=1e-12, rtol=5e-15)
    # The search radius is fixed in decimal log-return units, independent of the test data.
    limit = 2.0
    roots, pattern = crossings(g, t, limit)
    if max(abs(x)) >= limit:
        raise ValueError(f"{s} outside search domain")
    parts = dict(stock=s, ordinary_days=int(sum(~e)), extreme_days=int(sum(e)),
                 ordinary_sum=d[~e].sum(), extreme_sum=d[e].sum(), total=d.sum(),
                 ordinary_mean=d[~e].mean() if (~e).any() else '', extreme_mean=d[e].mean() if e.any() else "",
                 ordinary_supplies_net=bool(d.sum() > 0 and d[e].sum() <= 0),
                 extreme_merton_wins=int(sum(d[e] > 0)), extreme_gbm_wins=int(sum(d[e] < 0)),
                 log_ratio_zero=float(advantage(0., g, t)), domain_plus_minus_pct=100*limit,
                 crossings=len(roots), roots_pct=" | ".join(f"{100*r:.10f}" for r in roots),
                 regions_left_to_right=pattern)
    calibration = []
    for level, c, pg, pm in zip(LEVELS, u, gbm.tail(u, *g), merton.tail(u, t)):
        event = abs(test) > c
        freq, k = event.mean(), int(event.sum())
        err_g, err_m = abs(freq-pg), abs(freq-pm)
        def event_ll(p):
            return k*np.log(p)+(len(test)-k)*np.log1p(-p)
        eg, em = event_ll(pg), event_ll(pm)
        occ = em-eg
        cond = d.sum()-occ
        a, b = score_split(test, g, t, c, pg, pm)
        assert_allclose(a+b, d, atol=1e-12, rtol=5e-15)
        assert_allclose([occ, cond, occ+cond], [a.sum(), b.sum(), d.sum()], atol=1e-12, rtol=5e-15)
        calibration.append(dict(stock=s, percentile=round(100*level), cutoff_pct=100*c,
                                events=k, observed_pct=100*freq, gbm_pct=100*pg, merton_pct=100*pm,
                                gbm_error_pp=100*err_g, merton_error_pp=100*err_m,
                                error_gain_pp=100*(err_g-err_m), gbm_event_ll=eg, merton_event_ll=em,
                                occurrence=occ, conditional=cond, total=d.sum(),
                                merton_driver=("occurrence" if occ > cond else "conditional"
                                               if occ < cond else "tie") if d.sum() > 0 else ""))
    return perf, parts, calibration, daily, roots


def weights(names, balanced):
    """Equal stock weights or equal sectors with equal weights within each sector."""
    if not balanced:
        return np.full(len(names), 1/len(names))
    sectors = [CORE[s] for s in names]
    return np.array([1/(len(set(sectors))*sectors.count(k)) for k in sectors])


def summarize(label, names, scores, balanced=False):
    """Combine stock metrics using fixed company weights shared across dates."""
    w = weights(names, balanced)
    perf, parts, cal, daily, _ = zip(*(scores[s] for s in names))
    gains = np.array([r["mean_gain"] for r in perf])
    ordinary = np.array([r["ordinary_sum"] for r in parts])/350
    extreme = np.array([r["extreme_sum"] for r in parts])/350
    def percent(mask):
        return round(100*(w @ mask), 10)

    row = dict(group=label, weighting="sector" if balanced else "stock", stocks=len(names),
               sectors=len({CORE[s] for s in names}), merton_wins=int(sum(gains > 0)),
               win_pct=percent(gains > 0), mean_gain=w@gains, stock_median=np.median(gains),
               ordinary_positive=int(sum(ordinary > 0)), ordinary_positive_pct=percent(ordinary > 0),
               extreme_positive=int(sum(extreme > 0)), extreme_positive_pct=percent(extreme > 0),
               ordinary_supplies_net=sum(r["ordinary_supplies_net"] for r in parts),
               ordinary_daily=w@ordinary, extreme_daily=w@extreme)
    for i, q in enumerate((90, 95, 99)):
        errors = np.array([[r[i]["gbm_error_pp"], r[i]["merton_error_pp"]] for r in cal])
        row[f"gbm_mae{q}_pp"], row[f"merton_mae{q}_pp"] = w@errors
        win = errors[:, 1] < errors[:, 0]
        row[f"merton_closer{q}"] = int(win.sum())
        row[f"merton_closer{q}_pct"] = percent(win)
        row[f"merton_event_wins{q}"] = sum(bool(r[i]["occurrence"] > 0) for r in cal)
    return row, np.einsum("i,ijk->jk", w, daily)


def analyze():
    """Reconstruct the baseline, then analyze the 33 core companies."""
    (OUT/"tables").mkdir(parents=True, exist_ok=True)
    (OUT/"supplementary").mkdir(parents=True, exist_ok=True)
    dates, panel_data, audit = panel()
    assert_array_equal(dates[[0, 1399, 1400, -1]].astype(str),
                       ["2020-01-03", "2025-07-30", "2025-07-31", "2026-12-18"])
    training = {s: x[:1400] for s, x in panel_data.items()}
    manifest, _ = classify(training)
    models = fitted(training)
    export("tables/asset_manifest", manifest)
    export("supplementary/audit", audit)
    scores = {s: evaluate(s, x, models[s]) for s, x in panel_data.items()}
    export("tables/model_performance", [r[0] for r in scores.values()])
    export("tables/likelihood_contributions", [r[1] for r in scores.values()])
    export("tables/extreme_calibration", [v for r in scores.values() for v in r[2]])

    draws = {b: block_indices(350, b) for b in BLOCKS}
    ci = [row for s, r in scores.items() for row in intervals(s, r[3], draws)]
    sectors, volatility, omitted = [], [], []
    membership = {"All": list(CORE)}
    for sector, (_, tickers) in SECTORS.items():
        names = tickers.split()
        membership[sector] = names
        row, daily = summarize(sector, names, scores)
        sectors.append(row)
        ci.extend(intervals(sector, daily, draws))
    for balanced in (False, True):
        label = "Core by sector" if balanced else "Core by stock"
        row, daily = summarize(label, list(CORE), scores, balanced)
        sectors.append(row)
        ci.extend(intervals(label, daily, draws))
    for group in GROUPS:
        names = [r["stock"] for r in manifest if r["role"] == "core" and r["volatility"] == group]
        membership[group] = names
        row, daily = summarize(group, names, scores)
        volatility.append(row)
        ci.extend(intervals(group, daily, draws))
    for excluded in [*CORE, *SECTORS]:
        names = [s for s in CORE if s != excluded and CORE[s] != excluded]
        row, _ = summarize(excluded, names, scores, balanced=True)
        omitted.append(row)
    export("tables/sector_summary", sectors)
    export("tables/volatility_summary", volatility)
    export("supplementary/block_intervals", ci)
    export("supplementary/leave_one_out", omitted)
    partitions = partition(panel_data, scores)
    gains, masks, _ = partitions
    roots = {s: scores[s][4] for s in CORE}
    magnitude_analysis(panel_data, membership, gains, masks, roots, draws, export)
    regional_analysis(membership, scores, draws, export, partitions)
    return training, models
