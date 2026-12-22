"""Cross-sector robustness on the original Phase 2 calendar. No network access."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq
from scipy.stats import kurtosis, norm, skew

from advantage import advantage, score_split
from main import PARAMS, ROOT, write_table
from reproduce import check_data, digest
from src import gbm, merton
from src.data import LEVELS, load_panel, split_returns
from validation import BLOCKS, REPS, SEED, block_indices, read

# Sample specified before scoring. Codes follow the February 2025 GICS framework.
SECTORS = {
    "Information Technology": (45, "NVDA MSFT INTC"),
    "Consumer Discretionary": (25, "TSLA MCD HD"),
    "Consumer Staples": (30, "PG KO WMT"),
    "Financials": (40, "JPM GS PGR"),
    "Health Care": (35, "JNJ UNH ISRG"),
    "Energy": (10, "XOM CVX SLB"),
    "Industrials": (20, "CAT UNP DE"),
    "Materials": (15, "LIN FCX NUE"),
    "Real Estate": (60, "O AMT PLD"),
    "Utilities": (55, "ED NEE DUK"),
    "Communication Services": (50, "META VZ DIS"),
}
CORE = {s: sector for sector, (_, names) in SECTORS.items() for s in names.split()}
ROLES = {**dict.fromkeys(CORE, "core"), "GME": "stress", "SPY": "benchmark"}
GROUPS = ("Lower", "Middle", "Higher")
OUT = ROOT/"results/robustness"


def export(name, rows):
    write_table(f"robustness/{name}.csv", list(rows[0]), [list(row.values()) for row in rows])


def panel():
    """Check raw files, session dates, corporate actions and adjusted price ratios."""
    check_data()
    dates, original = load_panel()
    calendar = np.r_[np.datetime64("2020-01-02"), dates].astype(str)
    hashes = {Path(name).stem: sha for sha, name in
              (line.split() for line in (ROOT/"data/robustness.sha256").read_text().splitlines())}
    if set(hashes) != set(ROLES)-original.keys():
        raise ValueError("Snapshot list differs from the frozen sample")
    with (ROOT/"data/daily.csv").open() as f:
        old = list(csv.DictReader(f))

    def day(timestamp):
        return datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()

    returns, audit = {}, []
    for stock in ROLES:
        if stock in original:
            rows = [r for r in old if r["ticker"] == stock]
            days = [r["date"] for r in rows]
            adj, close, dividends, splits = np.array([[float(r[k]) for r in rows] for k in
                ("adjusted_close_usd", "split_adjusted_close_usd", "cash_dividend_usd", "split_factor")])
        else:
            path = ROOT/f"data/robustness/{stock}.json"
            if not path.is_file() or digest(path) != hashes[stock]:
                raise ValueError(f"Missing or changed {stock} input. See docs/robustness_data.md")
            data = json.loads(path.read_bytes())["chart"]["result"][0]
            meta = data["meta"]
            if (meta["symbol"], meta["currency"], meta["instrumentType"]) != (
                    stock, "USD", "ETF" if stock == "SPY" else "EQUITY"):
                raise ValueError(f"Unexpected provider metadata for {stock}")
            days = list(map(day, data["timestamp"]))
            adj = np.array(data["indicators"]["adjclose"][0]["adjclose"], float)
            close = np.array(data["indicators"]["quote"][0]["close"], float)
            dividends, splits = np.zeros(len(days)), np.ones(len(days))
            for action in data.get("events", {}).get("dividends", {}).values():
                ex_date = day(action["date"])
                if days[0] <= ex_date <= days[-1]:
                    dividends[days.index(ex_date)] += action["amount"]
            for action in data.get("events", {}).get("splits", {}).values():
                splits[days.index(day(action["date"]))] *= action["numerator"]/action["denominator"]
        assert_array_equal(days, calendar, err_msg=stock)
        if (not np.isfinite([adj, close, dividends, splits]).all() or np.any(adj <= 0)
                or np.any(dividends < 0) or np.any(splits <= 0) or np.any(close <= dividends)):
            raise ValueError(f"Invalid prices or actions for {stock}")
        r = np.log(adj[1:]/adj[:-1])
        residual = abs(r-np.log(close[1:]/(close[:-1]-dividends[1:])))
        # Small distribution factors such as Realty Income's spin-off need separate review.
        large_split = abs(np.log(splits[1:])) > .1
        if residual.max() > 1e-6 or np.any(abs(r[large_split]) >= .5*abs(np.log(splits[1:][large_split]))):
            raise ValueError(f"Inspect corporate actions for {stock}")
        if stock in original:
            assert_array_equal(r, original[stock])
        returns[stock] = r
        audit.append(dict(stock=stock, closes=len(adj), dividends=int(sum(dividends > 0)),
                          action_factors=" | ".join(f"{d} {f:g}" for d, f in zip(days, splits) if f != 1),
                          max_adjustment_error=residual.max(),
                          abs_log_move_ge_20pct=" | ".join(dates[abs(r) >= .20].astype(str))))
    return dates, returns, audit


def classify(training):
    """Receive training arrays only. The reference assets cannot shift either boundary."""
    sd = {s: x.std(ddof=1) for s, x in training.items()}
    cuts = np.quantile([sd[s] for s in CORE], [1/3, 2/3])
    rows = []
    for s, x in training.items():
        sector = CORE.get(s, "")
        row = dict(stock=s, role=ROLES[s], gics=SECTORS[sector][0] if sector else "",
                   sector=sector, volatility=GROUPS[np.searchsorted(cuts, sd[s])],
                   training_n=len(x), daily_sd_pct=100*sd[s], annual_sd_pct=100*np.sqrt(252)*sd[s],
                   skew=skew(x, bias=False), excess_kurtosis=kurtosis(x, bias=False),
                   max_abs_pct=100*max(abs(x)))
        for q, u in zip((90, 95, 99), np.quantile(abs(x), LEVELS)):
            row[f"u{q}_pct"] = 100*u
            row[f"above_{q}"] = int(sum(abs(x) > u))
        rows.append(row)
    return rows, cuts



def fitted(training):
    """Reuse the four recorded estimates and run the original optimizer for new assets."""
    prior = {row["ticker"]: row for row in read("summary")}
    attempts = read("optimization")
    models = {}
    for s, x in training.items():
        if len(x) != 1400:
            raise ValueError(f"Unexpected training window for {s}")
        if s in prior:
            row = prior[s]
            g = float(row["gbm_m"]), float(row["gbm_sigma"])
            t = np.array([float(row["merton_"+k]) for k in PARAMS])
            assert_allclose(g, [x.mean(), x.std()], atol=1e-14, rtol=0)
        else:
            g = gbm.fit(x)
            t, starts, profiles = merton.fit(x)
            for label, trials in [("free", starts), ("fixed_lambda", profiles)]:
                for i, (ok, ll, v) in enumerate(trials, 1):
                    attempts.append(dict(ticker=s, search=label, run=i, converged=ok,
                                         train_log_likelihood=ll, **dict(zip(PARAMS, v))))
        free = [a for a in attempts if a["ticker"] == s and a["search"] == "free"
                and str(a["converged"]) == "True"]
        ll = merton.logpdf(x, t).sum()
        assert_allclose(ll, max([norm.logpdf(x, *g).sum()]+[float(a["train_log_likelihood"])
                                                         for a in free]), atol=1e-8, rtol=0)
        models[s] = (g, t, len(free), ll)
    export("diagnostics/optimization", attempts)
    return models


def crossings(g, t, limit):
    """Isolate sign changes at two resolutions. Tangencies do not reverse preference."""
    def locate(n):
        grid = np.linspace(-limit, limit, n+1)
        y = advantage(grid, g, t)
        if not np.isfinite(y).all():
            raise ValueError("Invalid density ratio")
        nz = np.flatnonzero(y)
        idx = np.flatnonzero(np.diff(np.signbit(y[nz])))
        return np.array([brentq(advantage, grid[nz[i]], grid[nz[i+1]], args=(g, t),
                                xtol=1e-14) for i in idx])

    roots = locate(16384)
    assert_allclose(roots, locate(4096), atol=1e-10, rtol=0)
    edges = np.r_[-limit, roots, limit]
    mid = (edges[1:]+edges[:-1])/2
    signs = np.sign(advantage(mid, g, t))
    if len(roots):
        assert_allclose(advantage(roots, g, t), 0, atol=1e-9)
        assert_array_equal(signs[:-1], -signs[1:])
    return roots, "".join({1: "M", -1: "G", 0: "="}[v] for v in signs)


def winner(value):
    return "Merton" if value > 0 else "GBM" if value < 0 else "tie"


def evaluate(s, x, model):
    g, t, converged, ll = model
    _, test, u = split_returns(x)
    ng, nm = -norm.logpdf(test, *g).mean(), -merton.logpdf(test, t).mean()
    d = advantage(test, g, t)
    assert_allclose(d.mean(), ng-nm, atol=1e-12, rtol=0)
    perf = dict(stock=s, n=len(test), gbm_nll=ng, merton_nll=nm, mean_gain=d.mean(),
                total_gain=d.sum(), winner=winner(d.mean()), gbm_m=g[0], gbm_sigma=g[1],
                **dict(zip(PARAMS, t)), converged_of_8=converged, train_log_likelihood=ll)
    e = abs(test) > u[0]
    daily = np.column_stack([d, d*~e, d*e])
    assert_allclose(daily[:, 1:].sum(), d.sum(), atol=1e-12, rtol=0)
    # An adaptive display range covers both the data and six fitted Gaussian SDs.
    limit = max(6*g[1], 1.05*max(abs(x)))
    roots, pattern = crossings(g, t, limit)
    parts = dict(stock=s, ordinary_days=int(sum(~e)), extreme_days=int(sum(e)),
                 ordinary_sum=d[~e].sum(), extreme_sum=d[e].sum(), total=d.sum(),
                 ordinary_mean=d[~e].mean(), extreme_mean=d[e].mean() if e.any() else "",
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
        assert_allclose(a+b, d, atol=1e-12, rtol=0)
        assert_allclose([occ, cond, occ+cond], [a.sum(), b.sum(), d.sum()], atol=1e-12, rtol=0)
        calibration.append(dict(stock=s, percentile=round(100*level), cutoff_pct=100*c,
                                events=k, observed_pct=100*freq, gbm_pct=100*pg, merton_pct=100*pm,
                                gbm_error_pp=100*err_g, merton_error_pp=100*err_m,
                                error_gain_pp=100*(err_g-err_m), gbm_event_ll=eg, merton_event_ll=em,
                                occurrence=occ, conditional=cond, total=d.sum(),
                                merton_driver=("occurrence" if occ > cond else "conditional"
                                               if occ < cond else "tie") if d.sum() > 0 else ""))
    return perf, parts, calibration, daily


def weights(names, balanced):
    if not balanced:
        return np.full(len(names), 1/len(names))
    sectors = [CORE[s] for s in names]
    return np.array([1/(len(set(sectors))*sectors.count(k)) for k in sectors])


def summarize(label, names, scores, balanced=False):
    w = weights(names, balanced)
    perf, parts, cal, daily = zip(*(scores[s] for s in names))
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


def intervals(label, daily, draws):
    """Average stocks by date before using common date blocks, preserving market shocks."""
    means = daily.mean(axis=0)
    for length, idx in draws.items():
        boot = daily[idx].mean(axis=1)
        assert_allclose(boot[:, 1:].sum(axis=1), boot[:, 0], atol=1e-12, rtol=0)
        row = dict(group=label, block_days=length, seed=SEED, replicates=REPS)
        for key, estimate, vals in zip(("total", "ordinary", "extreme"), means, boot.T):
            row[key] = estimate
            row[key+"_lo"], row[key+"_hi"] = np.quantile(vals, [.025, .975])
        yield row


def analyze():
    (OUT/"diagnostics").mkdir(parents=True, exist_ok=True)
    dates, panel_data, audit = panel()
    assert_array_equal(dates[[0, 1399, 1400, -1]].astype(str),
                       ["2020-01-03", "2025-07-30", "2025-07-31", "2026-12-18"])
    training = {s: x[:1400] for s, x in panel_data.items()}
    manifest, cuts = classify(training)
    export("asset_manifest", manifest)
    export("diagnostics/audit", audit)
    models = fitted(training)
    scores = {s: evaluate(s, x, models[s]) for s, x in panel_data.items()}
    export("model_performance", [r[0] for r in scores.values()])
    export("likelihood_contributions", [r[1] for r in scores.values()])
    export("extreme_calibration", [v for r in scores.values() for v in r[2]])

    draws = {b: block_indices(350, b) for b in BLOCKS}
    ci = [row for s, r in scores.items() for row in intervals(s, r[3], draws)]
    sectors, volatility, omitted = [], [], []
    for sector, (_, tickers) in SECTORS.items():
        names = tickers.split()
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
        row, daily = summarize(group, names, scores)
        volatility.append(row)
        ci.extend(intervals(group, daily, draws))
    for excluded in [*CORE, *SECTORS]:
        names = [s for s in CORE if s != excluded and CORE[s] != excluded]
        row, _ = summarize(excluded, names, scores, balanced=True)
        omitted.append(row)
    export("sector_summary", sectors)
    export("volatility_summary", volatility)
    export("diagnostics/block_intervals", ci)
    export("diagnostics/leave_one_out", omitted)
    print(f"{len(scores)} assets. Training SD boundaries (%) {100*cuts}.")


if __name__ == "__main__":
    from src.robustness_figures import render

    analyze()
    render(OUT, ROOT/"figures")
