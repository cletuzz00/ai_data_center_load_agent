"""Load ValidationToleranceConfig from config/validator.yaml."""

from __future__ import annotations

import hashlib
from pathlib import Path

from shared.paths import repo_root

import yaml
from pydantic import BaseModel, ConfigDict

_DEFAULT_PATH = repo_root() / "config" / "validator.yaml"


class ValidationToleranceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rtol: float = 1.0e-6
    atol: float = 1.0e-6
    time_atol_seconds: float = 1.0e-6
    sample_count_tolerance: int = 0
    capacity_warning_percent: float = 95.0
    require_non_negative_reactive: bool = True
    null_server_power_defaults_to_zero: bool = True


def load_validator_config(path: Path | str | None = None) -> ValidationToleranceConfig:
    config_path = Path(path) if path is not None else _DEFAULT_PATH
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"invalid validator config: {config_path}")
    return ValidationToleranceConfig.model_validate(raw)


def config_hash(path: Path | str | None = None) -> str:
    config_path = Path(path) if path is not None else _DEFAULT_PATH
    payload = config_path.read_bytes()
    return hashlib.sha256(payload).hexdigest()
