"""Daily compound Poisson–Gaussian log returns, with training-only estimation."""

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, logsumexp, ndtr
from scipy.stats import poisson

TOL = 1e-14  # Maximum omitted Poisson probability, not a relative PDF error bound.


def components(m, sigma, rate, mu_j, sigma_j):
    if not (sigma > 0 and sigma_j > 0 and rate >= 0):
        raise ValueError("Invalid diffusion scale, jump scale or intensity")
    if rate == 0:
        return np.array([0.]), np.array([m]), np.array([sigma**2])
    k_max = int(poisson.isf(TOL, rate))
    while poisson.sf(k_max, rate) > TOL:
        k_max += 1
    k = np.arange(k_max + 1)
    log_w = k * np.log(rate) - rate - gammaln(k + 1)
    return log_w, m + k * mu_j, sigma**2 + k * sigma_j**2


def logpdf(x, theta, gradient=False):
    """Optionally return the summed score in (m, log σ, log λ, μ_J, log σ_J)."""
    log_w, means, var = components(*theta)
    delta = np.asarray(x)[..., None] - means
    terms = log_w - 0.5 * (np.log(2 * np.pi * var) + delta**2 / var)
    lp = logsumexp(terms, axis=-1)
    if not gradient:
        return lp

    _, sigma, rate, _, sigma_j = theta
    k = np.arange(len(var))
    weights = np.exp(terms - lp[..., None])
    d_mean = weights * delta / var
    d_var = weights * ((delta**2 / var) - 1) / var
    score = [d_mean.sum(), sigma**2 * d_var.sum(), (weights * (k - rate)).sum(),
             (k * d_mean).sum(), sigma_j**2 * (k * d_var).sum()]
    return lp, np.array(score)


def tail(u, theta):
    log_w, means, var = components(*theta)
    u = np.asarray(u)[..., None]
    sd = np.sqrt(var)
    both = ndtr((-u - means) / sd) + ndtr((means - u) / sd)
    return np.sum(np.exp(log_w) * both, axis=-1)


def quantiles(levels, theta):
    """Invert the signed return CDF, distinct from quantiles of |r|."""
    log_w, means, var = components(*theta)
    sd = np.sqrt(var)
    weights = np.exp(log_w)

    def cdf(x):
        return weights @ ndtr((x - means) / sd)

    lo, hi = min(means - 10 * sd), max(means + 10 * sd)
    return np.array([brentq(lambda x: cdf(x) - q, lo, hi) for q in levels])


def fit(train):
    """Scale by the training SD for conditioning. Keep the exact zero-rate case separate."""
    scale = train.std()
    x = train / scale
    mean = x.mean()

    def unpack(z):
        return z[0], np.exp(z[1]), np.exp(z[2]), z[3], np.exp(z[4])

    def objective(z):
        lp, score = logpdf(x, unpack(z), gradient=True)
        return -lp.sum(), -score

    def optimize(start, fixed=False):
        m, sd, rate, jump, jsd = start
        z = [m, np.log(sd), np.log(rate), jump, np.log(jsd)]
        rate_bounds = (z[2], z[2]) if fixed else (np.log(1e-7), np.log(10))
        # Prevent an arbitrarily narrow no-jump component centered on one observation.
        bounds = [(None, None), (np.log(.01), None), rate_bounds,
                  (None, None), (np.log(.0001), None)]
        result = minimize(objective, z, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 500})
        theta = np.array(unpack(result.x)) * [scale, scale, 1, scale, scale]
        return result.success, logpdf(train, theta).sum(), theta

    fits = []
    for rate, jump, jsd in [(.005, -1, 3), (.03, 1, 2), (.1, 0, 1.8),
                            (.25, -.5, 1.4), (.5, .5, 1), (1, 0, .8),
                            (2, -.2, .6), (4, .2, .4)]:
        sd = np.sqrt(max(.1, 1 - rate * (jump**2 + jsd**2)))
        fits.append(optimize((mean - rate * jump, sd, rate, jump, jsd)))
    zero = np.array([train.mean(), scale, 0, 0, scale])
    candidates = [(logpdf(train, zero).sum(), zero)]
    candidates.extend((ll, theta) for ok, ll, theta in fits if ok and np.isfinite(ll))
    if len(candidates) == 1:
        raise RuntimeError("No Merton start converged.")
    _, best = max(candidates, key=lambda item: item[0])

    # Refit nuisance parameters at different rates to probe a flat likelihood.
    profile = []
    for factor in (.5, .75, 1.25, 1.5):
        if 0 < best[2] * factor <= 10:
            start = best / [scale, scale, 1, scale, scale]
            start[2] *= factor
            profile.append(optimize(start, fixed=True))
    return best, fits, profile
