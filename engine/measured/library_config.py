"""Load always-on measured library config."""

from __future__ import annotations

from pathlib import Path

import yaml

from engine.measured.models import MeasuredLibraryConfig
from shared.paths import repo_root

DEFAULT_PATH = repo_root() / "config" / "measured_library.yaml"


def load_measured_library_config(
    path: Path | str | None = None,
) -> MeasuredLibraryConfig:
    config_path = Path(path) if path is not None else DEFAULT_PATH
    if not config_path.is_file():
        return MeasuredLibraryConfig()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"invalid measured library config: {config_path}")
    return MeasuredLibraryConfig.model_validate(raw)
