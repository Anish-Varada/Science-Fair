"""Shared generator registry and collision-proof experiment seed design."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .events import threshold_absolute_returns
from .simulate_brownian import simulate_independent_normal_returns
from .simulate_fractional_volatility import simulate_fractional_volatility
from .simulate_garch import simulate_garch11
from .simulate_hawkes import simulate_bernoulli_hawkes
from .simulate_hmm import simulate_two_state_hmm
from .simulation import SimulationResult


Generator = Callable[..., SimulationResult]

GENERATORS: tuple[tuple[str, Generator], ...] = (
    ("Independent", simulate_independent_normal_returns),
    ("True Hawkes", simulate_bernoulli_hawkes),
    ("GARCH(1,1)", simulate_garch11),
    ("Fractional volatility", simulate_fractional_volatility),
    ("Two-state HMM", simulate_two_state_hmm),
)

# Each phase occupies a visibly distinct integer namespace. A generator gets a
# block of 100,000 seeds inside its phase. The helper validates every index,
# preventing the accidental overlap that occurred in the first exploratory run.
PHASE_BASES = {
    "pilot": 510_000_000,
    "null": 610_000_000,
    "evaluation": 710_000_000,
}
GENERATOR_STRIDE = 100_000


def experiment_seed(phase: str, generator_index: int, replicate: int) -> int:
    """Return a deterministic seed from a non-overlapping phase namespace."""

    if phase not in PHASE_BASES:
        raise ValueError(f"Unknown phase {phase!r}; choose from {sorted(PHASE_BASES)}.")
    if not 0 <= generator_index < len(GENERATORS):
        raise ValueError("generator_index is outside the registered generator range.")
    if not 0 <= replicate < GENERATOR_STRIDE:
        raise ValueError(f"replicate must lie in [0, {GENERATOR_STRIDE}).")
    return PHASE_BASES[phase] + generator_index * GENERATOR_STRIDE + replicate


def event_sequence(
    simulation: SimulationResult,
) -> tuple[np.ndarray, float, int]:
    """Return binary events, threshold, and training length for any generator."""

    if simulation.events is not None:
        train_size = int(0.75 * len(simulation.events))
        return simulation.events, float("nan"), train_size
    assert simulation.returns is not None
    converted = threshold_absolute_returns(simulation.returns)
    return converted.events, converted.threshold, converted.train_size


def assert_unique_seeds(seeds: list[int]) -> None:
    """Fail loudly if any experiment seed is reused."""

    if len(seeds) != len(set(seeds)):
        raise ValueError("Experiment seed collision detected.")

