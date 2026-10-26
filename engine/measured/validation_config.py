"""Load MeasuredValidationConfig and pipeline retry settings."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from engine.measured.models import MeasuredValidationConfig
from shared.paths import repo_root

DEFAULT_MEASURED_VALIDATION_PATH = repo_root() / "config" / "measured_validation.yaml"
DEFAULT_PIPELINE_RETRY_PATH = repo_root() / "config" / "pipeline_retry.yaml"


class PipelineRetryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_pipeline_restarts: int = Field(default=10, ge=1)
    wall_clock_seconds: float = Field(default=7200.0, gt=0)
    programmer_retries: int = Field(default=5, ge=1)
    max_design_attempts: int = Field(default=10, ge=1)
    stop_when_valid_with_measured: bool = False


def load_measured_validation_config(
    path: Path | str | None = None,
) -> MeasuredValidationConfig:
    config_path = Path(path) if path is not None else DEFAULT_MEASURED_VALIDATION_PATH
    if not config_path.is_file():
        return MeasuredValidationConfig()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        return MeasuredValidationConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"invalid measured validation config: {config_path}")
    return MeasuredValidationConfig.model_validate(raw)


def load_pipeline_retry_config(path: Path | str | None = None) -> PipelineRetryConfig:
    config_path = Path(path) if path is not None else DEFAULT_PIPELINE_RETRY_PATH
    if not config_path.is_file():
        return PipelineRetryConfig()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        return PipelineRetryConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"invalid pipeline retry config: {config_path}")
    return PipelineRetryConfig.model_validate(raw)
