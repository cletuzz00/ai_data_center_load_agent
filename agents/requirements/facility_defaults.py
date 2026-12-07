"""Load documented facility defaults (cooling overhead split, ramp, util dynamics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from agents.requirements.schema import DataCenterSpec
from shared.paths import repo_root

DEFAULT_FACILITY_DEFAULTS_PATH = repo_root() / "config" / "facility_defaults.yaml"

_DEFAULTS_FALLBACK: dict[str, Any] = {
    "cooling_fraction_of_overhead": 0.85,
    "max_ramp_fraction_of_site_capacity_per_min": 0.02,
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


def default_max_ramp_mw_per_min(
    site_capacity_mw: float,
    *,
    path: Path | str | None = None,
) -> float:
    """Capacity-fraction ramp default: fraction * site_capacity_mw."""
    if site_capacity_mw <= 0.0:
        raise ValueError(f"site_capacity_mw must be > 0, got {site_capacity_mw}")
    raw = load_facility_defaults(path)
    fraction = float(raw.get("max_ramp_fraction_of_site_capacity_per_min", 0.02))
    if fraction <= 0.0:
        raise ValueError(
            "max_ramp_fraction_of_site_capacity_per_min in defaults must be > 0, "
            f"got {fraction}"
        )
    return fraction * float(site_capacity_mw)


def apply_facility_spec_defaults(spec: DataCenterSpec) -> DataCenterSpec:
    """Fill omitted facility fields from documented defaults (not user-confirmed).

    Currently sets max_ramp_mw_per_min from site capacity when unset.
    Leaves explicit user values untouched.
    """
    updates: dict[str, Any] = {}
    if (
        spec.max_ramp_mw_per_min is None
        and spec.site_capacity_mw is not None
        and float(spec.site_capacity_mw) > 0.0
    ):
        updates["max_ramp_mw_per_min"] = default_max_ramp_mw_per_min(
            float(spec.site_capacity_mw)
        )
    if not updates:
        return spec
    return spec.model_copy(update=updates)
