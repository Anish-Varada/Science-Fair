"""Evaluate fixed log scores in bands defined only by training return magnitudes."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .data import CORE, split_returns
from .decomposition import REGIONS, metrics
from .validation import REPS, SEED

SIZES = ("small", "intermediate", "large")
DECILES = tuple(f"D{i}" for i in range(1, 11))


def decile_codes(train, test):
    """Use nine training cutoffs, with equality assigned to the lower bin."""
    cuts = np.quantile(np.abs(train), np.arange(1, 10)/10, method="linear")
    return cuts, np.searchsorted(cuts, np.abs(test), side="left")


def size_masks(codes, split=5):
    """Combine zero-based deciles, keeping the upper decile fixed."""
    return (codes < split, (codes >= split) & (codes < 9), codes == 9)


def describe(label, mask, gains):
    """Count stock-level wins separately from the pooled contribution."""
    sums = (mask*gains).sum(axis=1)
    return dict(band=label, stocks=len(sums), merton_wins=int(sum(sums > 0)),
                gbm_wins=int(sum(sums < 0)), **metrics(mask, gains))


def intervals(by_date, draws):
    """Resample all band contributions together using the original calendar draws."""
    labels = list(by_date)
    daily = np.column_stack(list(by_date.values()))
    for length, idx in draws.items():
        boot = daily[idx].mean(axis=1)
        low, high = np.quantile(boot, [.025, .975], axis=0)
        for label, mean, lo, hi in zip(labels, daily.mean(axis=0), low, high, strict=True):
            yield dict(band=label, block_days=length, seed=SEED, replicates=REPS,
                       daily=mean, low=lo, high=hi)


def magnitude_analysis(panel, membership, gains, regions, roots, draws, export):
    """Build the magnitude tables and reconcile them with the density partition."""
    names = list(CORE)
    boundaries, labels = [], []
    for s in names:
        train, test, u = split_returns(panel[s])
        cuts, codes = decile_codes(train, test)
        assert_array_equal(codes == 9, np.abs(test) > u[0])
        labels.append(codes)
        # Compare the independently defined cutoffs with the asymmetric fitted roots.
        a, b, c, e = roots[s]
        boundaries.append(dict(stock=s, **{f"p{k*10}_pct": 100*cut
                                           for k, cut in enumerate(cuts, 1)},
                               inner_near_pct=100*min(-b, c), inner_far_pct=100*max(-b, c),
                               outer_near_pct=100*min(-a, e),
                               small_inside_center=cuts[4] < min(-b, c),
                               d9_inside_shoulders=max(-b, c) < cuts[7] < cuts[8] < min(-a, e)))
    codes = np.stack(labels)
    sizes = dict(zip(SIZES, size_masks(codes), strict=True))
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
            for k, region in enumerate(REGIONS):
                cell = mask[ix] & regions[ix, :, k]
                joint.append(dict(group=key, band=name, region=region, **metrics(cell, gains[ix])))
            assert_allclose(sum(r["gain"] for r in joint[-3:]), gains[ix][mask[ix]].sum(),
                            atol=1e-10, rtol=0)

    by_date = {name: (mask*gains).mean(axis=0) for name, mask in {**sizes, **bins}.items()}
    by_date["small_minus_large"] = by_date["small"] - by_date["large"]
    by_date["without_small"] = by_date["intermediate"] + by_date["large"]
    sensitivity = []
    for split in (4, 5, 6):
        for name, mask in zip(SIZES, size_masks(codes, split), strict=True):
            sensitivity.append(dict(lower_cutoff=split*10, **describe(name, mask, gains)))
            if split != 5 and name != "large":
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
    export("supplementary/magnitude_intervals", list(intervals(by_date, draws)))
    export("supplementary/magnitude_sensitivity", sensitivity)
    export("supplementary/magnitude_influence", influence)
