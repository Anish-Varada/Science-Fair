"""Load and validate version-controlled experiment parameter files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_CONFIG = PROJECT_ROOT / "config" / "candidate_matched_parameters.json"
FROZEN_CONFIG = PROJECT_ROOT / "config" / "final_generator_parameters.json"


def load_parameter_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    required = {
        "Independent",
        "True Hawkes",
        "GARCH(1,1)",
        "Fractional volatility",
        "Two-state HMM",
    }
    found = set(config.get("generators", {}))
    if found != required:
        raise ValueError(
            f"Parameter file must contain exactly {sorted(required)}; found {sorted(found)}."
        )
    return config
