"""Load plausibility ranges from config/plausibility.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from shared.paths import repo_root

DEFAULT_PATH = repo_root() / "config" / "plausibility.yaml"


class LoadFactorBand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: float
    max: float


class PlausibilityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provenance: str = "assumption_pending_review"
    blocking: bool = True
    min_total_cv: float = 0.005
    min_utilization_std: float = 0.02
    max_capacity_pin_fraction: float = 0.95
    min_lag1_autocorr: float = 0.05
    min_ramp_fraction_of_dynamic_range: float = 0.001
    max_ramp_fraction_of_dynamic_range: float = 2.0
    load_factor: dict[str, LoadFactorBand] = Field(default_factory=dict)
    workload_mean_util_tolerance: float = 0.15


def load_plausibility_config(path: Path | str | None = None) -> PlausibilityConfig:
    config_path = Path(path) if path is not None else DEFAULT_PATH
    if not config_path.is_file():
        return PlausibilityConfig()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"invalid plausibility config: {config_path}")
    return PlausibilityConfig.model_validate(raw)
