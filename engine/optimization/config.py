"""Load OptimizationConfig from config/optimization.yaml."""

from __future__ import annotations

from pathlib import Path

from shared.paths import repo_root

import yaml

from engine.optimization.models import OptimizationConfig

DEFAULT_CONFIG_PATH = repo_root() / "config" / "optimization.yaml"


def load_optimization_config(path: Path | str | None = None) -> OptimizationConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        return OptimizationConfig()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        return OptimizationConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"invalid optimization config file: {config_path}")
    return OptimizationConfig.model_validate(raw)
