"""Synchronized moving-block bootstrap, conditional on frozen estimates."""

import numpy as np
from numpy.testing import assert_allclose

SEED, REPS = 20261221, 2000
BLOCKS = (5, 10, 20)


def block_indices(n, length, seed=SEED):
    """Ordinary overlapping blocks sampled with replacement, no end-to-start wrap."""
    if not 1 <= length <= n:
        raise ValueError("Invalid block size")
    rng = np.random.default_rng([seed, n, length])
    starts = rng.integers(n-length+1, size=(REPS, (n+length-1)//length))
    return (starts[..., None]+np.arange(length)).reshape(REPS, -1)[:, :n]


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
