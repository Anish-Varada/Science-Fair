"""Evaluate fixed log scores in bands defined only by training return magnitudes."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .data import CORE, split_returns
from .decomposition import REGIONS, metrics
from .validation import REPS, SEED

SIZES = ("small", "intermediate", "large", "extreme")
DECILES = tuple(f"D{i}" for i in range(1, 11))


def decile_codes(train, test):
    """Use nine training cutoffs, with equality assigned to the lower bin."""
    cuts = np.quantile(np.abs(train), np.arange(1, 10)/10, method="linear")
    return cuts, np.searchsorted(cuts, np.abs(test), side="left")


def magnitude_codes(train, test, split=5):
    """Use only training magnitudes. Ties at the median enter intermediate."""
    median, p90, p99 = np.quantile(np.abs(train), [split/10, .9, .99], method="linear")
    value = np.abs(test)
    return (value >= median).astype(int) + (value > p90) + (value > p99)


def size_masks(codes):
    """One mask per size category, ordered from small to extreme."""
    return tuple(codes == k for k in range(len(SIZES)))


def describe(label, mask, gains):
    """Count positive and negative stock sums, leaving empty bands unscored."""
    sums = (mask*gains).sum(axis=1)
    return dict(band=label, stocks=len(sums), merton_wins=int(sum(sums > 0)),
                gbm_wins=int(sum(sums < 0)), **metrics(mask, gains))


def intervals(by_date, draws, sizes):
    """Resample all band contributions together using the original calendar draws."""
    labels = list(by_date)
    daily = np.column_stack(list(by_date.values()))
    for length, idx in draws.items():
        boot = daily[idx].mean(axis=1)
        low, high = np.quantile(boot, [.025, .975], axis=0)
        # Recompute the denominator on each draw for the conditional mean.
        conditional = {}
        for name, mask in sizes.items():
            counts = mask.sum(axis=0)[idx].sum(axis=1)
            valid = counts > 0
            sums = boot[valid, labels.index(name)] * mask.size
            means = sums / counts[valid]
            limits = np.quantile(means, [.025, .975]) if len(means) else ("", "")
            conditional[name] = (len(means), *limits)
        for label, mean, lo, hi in zip(labels, daily.mean(axis=0), low, high, strict=True):
            valid, mean_lo, mean_hi = conditional.get(label, ("", "", ""))
            yield dict(band=label, block_days=length, seed=SEED, replicates=REPS,
                       daily=mean, low=lo, high=hi, within_valid=valid,
                       within_low=mean_lo, within_high=mean_hi)


def magnitude_analysis(panel, membership, gains, regions, roots, draws, export):
    """Build the magnitude tables and reconcile them with the density partition."""
    names = list(CORE)
    boundaries, labels, size_labels, samples = [], [], [], []
    for s in names:
        train, test, u = split_returns(panel[s])
        samples.append((train, test))
        cuts, codes = decile_codes(train, test)
        assert_array_equal(codes == 9, np.abs(test) > u[0])
        labels.append(codes)
        size = magnitude_codes(train, test)
        assert_array_equal(size >= 2, codes == 9)
        assert_array_equal(size == 3, np.abs(test) > u[2])
        size_labels.append(size)
        # Compare the independently defined cutoffs with the asymmetric fitted roots.
        a, b, c, e = roots[s]
        boundaries.append(dict(stock=s, **{f"p{k*10}_pct": 100*cut
                                           for k, cut in enumerate(cuts, 1)},
                               p99_pct=100*u[2], inner_near_pct=100*min(-b, c), inner_far_pct=100*max(-b, c),
                               outer_near_pct=100*min(-a, e),
                               small_inside_center=cuts[4] < min(-b, c),
                               d9_inside_shoulders=max(-b, c) < cuts[7] < cuts[8] < min(-a, e)))
    codes = np.stack(labels)
    sizes = dict(zip(SIZES, size_masks(np.stack(size_labels)), strict=True))
    bins = {name: codes == j for j, name in enumerate(DECILES)}
    for masks in (sizes, bins):
        assert_array_equal(np.sum(list(masks.values()), axis=0), np.ones_like(gains))

    bands, deciles, joint = [], [], []
    for key, members in {**membership, **{s: [s] for s in names}}.items():
        ix = [names.index(s) for s in members]
        for masks, rows in ((sizes, bands), (bins, deciles)):
            for name, mask in masks.items():
                rows.append(dict(group=key, **describe(name, mask[ix], gains[ix])))
            assert_allclose(sum(r["gain"] for r in rows[-len(masks):]),
                            gains[ix].sum(), atol=1e-10, rtol=0)
        for name, mask in sizes.items():
            band_count = mask[ix].sum()
            for k, region in enumerate(REGIONS):
                cell = mask[ix] & regions[ix, :, k]
                fraction = cell.sum()/band_count if band_count else ""
                joint.append(dict(group=key, band=name, region=region, fraction_of_band=fraction,
                                  **metrics(cell, gains[ix])))
            assert_allclose(sum(r["gain"] for r in joint[-3:]), gains[ix][mask[ix]].sum(),
                            atol=1e-10, rtol=0)

    by_date = {name: (mask*gains).mean(axis=0) for name, mask in {**sizes, **bins}.items()}
    by_date["small_minus_large"] = by_date["small"] - by_date["large"]
    by_date["without_small"] = by_date["intermediate"] + by_date["large"] + by_date["extreme"]
    sensitivity = []
    for split in (4, 5, 6):
        alternative = np.stack([magnitude_codes(train, test, split) for train, test in samples])
        for name, mask in zip(SIZES, size_masks(alternative), strict=True):
            sensitivity.append(dict(lower_cutoff=split*10, **describe(name, mask, gains)))
            if split != 5 and name in ("small", "intermediate"):
                by_date[f"{name}_p{split*10}"] = (mask*gains).mean(axis=0)

    # Omit each company in turn and measure concentration without cancellation.
    influence = []
    for name, mask in {**sizes, "without_small": ~sizes["small"]}.items():
        values = mask*gains
        sums = values.sum(axis=1)
        omitted = (sums.sum()-sums)/((len(names)-1)*values.shape[1])
        top = np.sort(np.abs(values.ravel()))[::-1]
        influence.append(dict(**describe(name, mask, gains), min_daily_omit_one=omitted.min(),
                              max_daily_omit_one=omitted.max(),
                              top10_abs_share=top[:10].sum()/top.sum() if top.sum() else ""))

    export("tables/magnitude", bands)
    export("tables/deciles", deciles)
    export("tables/magnitude_regions", joint)
    export("supplementary/training_deciles", boundaries)
    export("supplementary/magnitude_intervals", list(intervals(by_date, draws, sizes)))
    export("supplementary/magnitude_sensitivity", sensitivity)
    export("supplementary/magnitude_influence", influence)
