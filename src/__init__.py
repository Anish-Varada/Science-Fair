"""Simulation tools for the Hawkes self-excitation science-fair project."""

from .events import EventConversion, threshold_absolute_returns
from .fano import fano_curve, fano_factor
from .fit_hawkes import HawkesFit, fit_bernoulli_hawkes
from .simulation import SimulationResult
from .simulate_brownian import simulate_independent_normal_returns
from .simulate_fractional_volatility import simulate_fractional_volatility
from .simulate_garch import simulate_garch11
from .simulate_hawkes import simulate_bernoulli_hawkes
from .simulate_hmm import simulate_two_state_hmm

__all__ = [
    "EventConversion",
    "HawkesFit",
    "SimulationResult",
    "fano_curve",
    "fano_factor",
    "fit_bernoulli_hawkes",
    "simulate_bernoulli_hawkes",
    "simulate_fractional_volatility",
    "simulate_garch11",
    "simulate_independent_normal_returns",
    "simulate_two_state_hmm",
    "threshold_absolute_returns",
]
