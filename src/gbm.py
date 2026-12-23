"""Gaussian maximum likelihood in daily log-return units."""

import numpy as np
from scipy.stats import norm


def fit(train):
    """Closed-form training MLE with divisor n."""
    return np.mean(train), np.std(train, ddof=0)


def tail(u, m, sigma):
    """Add both tails without subtracting near-one probabilities."""
    return norm.cdf(-u, loc=m, scale=sigma) + norm.sf(u, loc=m, scale=sigma)
