"""Load documented facility defaults (cooling overhead split, etc.)."""

from __future__ import annotations

from pathlib import Path

from shared.paths import repo_root
from typing import Any

import yaml

DEFAULT_FACILITY_DEFAULTS_PATH = repo_root() / "config" / "facility_defaults.yaml"


def load_facility_defaults(path: Path | str | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_FACILITY_DEFAULTS_PATH
    if not config_path.is_file():
        return {"cooling_fraction_of_overhead": 0.85}
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"invalid facility defaults file: {config_path}")
    return dict(raw)


def default_cooling_fraction_of_overhead(path: Path | str | None = None) -> float:
    raw = load_facility_defaults(path)
    value = float(raw.get("cooling_fraction_of_overhead", 0.85))
    if not (0.0 <= value <= 1.0):
        raise ValueError(
            f"cooling_fraction_of_overhead in defaults must be in [0, 1], got {value}"
        )
    return value
