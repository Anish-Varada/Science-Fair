"""Shared types and checks for all synthetic-data generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]


@dataclass(frozen=True)
class SimulationResult:
    """Output from one generator.

    Four generators populate ``returns``. The true Hawkes generator instead
    populates ``events`` directly. ``latent`` stores quantities that are known
    in a simulation but would normally be hidden in real market data.
    """

    name: str
    returns: FloatArray | None = None
    events: IntArray | None = None
    latent: Mapping[str, NDArray] = field(default_factory=dict)
    parameters: Mapping[str, float | int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.returns is None) == (self.events is None):
            raise ValueError("Exactly one of returns or events must be provided.")

        primary = self.returns if self.returns is not None else self.events
        assert primary is not None
        if primary.ndim != 1 or primary.size == 0:
            raise ValueError("The simulated sequence must be a nonempty 1-D array.")
        if not np.all(np.isfinite(primary)):
            raise ValueError("The simulated sequence contains a non-finite value.")

        if self.events is not None and not np.all(np.isin(self.events, (0, 1))):
            raise ValueError("Event sequences may contain only 0 and 1.")

        for key, values in self.latent.items():
            if values.ndim != 1 or len(values) != len(primary):
                raise ValueError(
                    f"Latent series {key!r} must be 1-D and match sequence length."
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Latent series {key!r} contains a non-finite value.")

    @property
    def n_days(self) -> int:
        """Number of retained observations after burn-in."""

        primary = self.returns if self.returns is not None else self.events
        assert primary is not None
        return len(primary)


def make_rng(seed: int | None) -> np.random.Generator:
    """Create a local random generator without changing global NumPy state."""

    return np.random.default_rng(seed)


def validate_lengths(n_days: int, burn_in: int) -> None:
    if not isinstance(n_days, int) or n_days <= 0:
        raise ValueError("n_days must be a positive integer.")
    if not isinstance(burn_in, int) or burn_in < 0:
        raise ValueError("burn_in must be a nonnegative integer.")
