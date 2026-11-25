"""Long-memory volatility generator driven by fractional Gaussian noise."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .simulation import SimulationResult, make_rng, validate_lengths


def fractional_gaussian_noise(
    n: int,
    *,
    hurst: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Generate unit-variance fractional Gaussian noise by Davies-Harte.

    Its theoretical lag-k covariance is

        0.5 * ((k+1)^(2H) - 2*k^(2H) + |k-1|^(2H)).
    """

    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer.")
    if not 0.0 < hurst < 1.0:
        raise ValueError("hurst must lie strictly between 0 and 1.")
    if hurst == 0.5:
        return rng.standard_normal(n)

    lags = np.arange(n, dtype=float)
    covariance = 0.5 * (
        np.abs(lags - 1.0) ** (2.0 * hurst)
        - 2.0 * lags ** (2.0 * hurst)
        + (lags + 1.0) ** (2.0 * hurst)
    )
    circulant_row = np.concatenate((covariance, [0.0], covariance[:0:-1]))
    eigenvalues = np.fft.fft(circulant_row).real

    tolerance = 1e-10 * max(1.0, float(np.max(eigenvalues)))
    if float(np.min(eigenvalues)) < -tolerance:
        raise RuntimeError(
            "Davies-Harte embedding produced negative eigenvalues for these "
            "settings. Try a longer sequence or a less extreme Hurst value."
        )
    eigenvalues = np.maximum(eigenvalues, 0.0)

    m = 2 * n
    coefficients = np.zeros(m, dtype=complex)
    coefficients[0] = np.sqrt(eigenvalues[0] / m) * rng.standard_normal()
    coefficients[n] = np.sqrt(eigenvalues[n] / m) * rng.standard_normal()
    if n > 1:
        real = rng.standard_normal(n - 1)
        imaginary = rng.standard_normal(n - 1)
        scale = np.sqrt(eigenvalues[1:n] / (2.0 * m))
        coefficients[1:n] = scale * (real + 1j * imaginary)
        coefficients[n + 1 :] = np.conjugate(coefficients[n - 1 : 0 : -1])

    # NumPy's FFT has no 1/m normalization, matching the scaling above.
    return np.fft.fft(coefficients).real[:n]


def simulate_fractional_volatility(
    *,
    n_days: int = 4_000,
    burn_in: int = 1_000,
    hurst: float = 0.80,
    volatility_scale: float = 0.50,
    log_volatility_mean: float | None = None,
    seed: int | None = None,
) -> SimulationResult:
    """Generate returns with long-memory, lognormal conditional volatility."""

    validate_lengths(n_days, burn_in)
    if not 0.5 < hurst < 1.0:
        raise ValueError("The long-memory design requires 0.5 < hurst < 1.")
    if not np.isfinite(volatility_scale) or volatility_scale <= 0.0:
        raise ValueError("volatility_scale must be positive and finite.")
    if log_volatility_mean is None:
        # This makes E[sigma_t^2] approximately one when fGn has variance one.
        log_volatility_mean = -(volatility_scale**2)
    if not np.isfinite(log_volatility_mean):
        raise ValueError("log_volatility_mean must be finite.")

    total = n_days + burn_in
    rng = make_rng(seed)
    fgn = fractional_gaussian_noise(total, hurst=hurst, rng=rng)
    log_volatility = log_volatility_mean + volatility_scale * fgn
    volatility = np.exp(log_volatility)
    innovations = rng.standard_normal(total)
    returns = volatility * innovations

    retained = slice(burn_in, None)
    return SimulationResult(
        name="fractional_volatility",
        returns=returns[retained],
        latent={
            "fractional_noise": fgn[retained],
            "log_volatility": log_volatility[retained],
            "conditional_volatility": volatility[retained],
            "innovation": innovations[retained],
        },
        parameters={
            "hurst": hurst,
            "volatility_scale": volatility_scale,
            "log_volatility_mean": log_volatility_mean,
            "burn_in": burn_in,
        },
    )
