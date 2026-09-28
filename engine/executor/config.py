"""Load executor timeouts and log bounds from YAML. No scattered literals."""

from __future__ import annotations

from pathlib import Path

from shared.paths import repo_root

import yaml
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CONFIG_PATH = repo_root() / "config" / "executor.yaml"


class ExecutorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    program_timeout_seconds: float = Field(default=60, gt=0)
    test_timeout_seconds: float = Field(default=60, gt=0)
    max_log_chars: int = Field(default=20_000, gt=0)


def load_executor_config(path: Path | str | None = None) -> ExecutorConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        return ExecutorConfig()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return ExecutorConfig()
    return ExecutorConfig.model_validate(raw)
