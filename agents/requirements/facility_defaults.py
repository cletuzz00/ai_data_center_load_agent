"""Load documented facility defaults for cooling and utilization dynamics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from shared.paths import repo_root

DEFAULT_FACILITY_DEFAULTS_PATH = repo_root() / "config" / "facility_defaults.yaml"

_DEFAULTS_FALLBACK: dict[str, Any] = {
    "cooling_fraction_of_overhead": 0.85,
    "utilization_correlation_seconds": 1800.0,
}


def load_facility_defaults(path: Path | str | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_FACILITY_DEFAULTS_PATH
    if not config_path.is_file():
        return dict(_DEFAULTS_FALLBACK)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"invalid facility defaults file: {config_path}")
    merged = dict(_DEFAULTS_FALLBACK)
    merged.update(raw)
    return merged


def default_cooling_fraction_of_overhead(path: Path | str | None = None) -> float:
    raw = load_facility_defaults(path)
    value = float(raw.get("cooling_fraction_of_overhead", 0.85))
    if not (0.0 <= value <= 1.0):
        raise ValueError(
            f"cooling_fraction_of_overhead in defaults must be in [0, 1], got {value}"
        )
    return value


def default_utilization_correlation_seconds(path: Path | str | None = None) -> float:
    raw = load_facility_defaults(path)
    value = float(raw.get("utilization_correlation_seconds", 1800.0))
    if value <= 0.0:
        raise ValueError(
            f"utilization_correlation_seconds in defaults must be > 0, got {value}"
        )
    return value
