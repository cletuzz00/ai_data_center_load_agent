"""Programmer LLM protocol and config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import yaml

from programmer.models import ProgrammerGeneration

DEFAULT_MODELS_PATH = Path("config/models.yaml")


class ProgrammerLLM(Protocol):
    def generate_program(self, prompt: str) -> ProgrammerGeneration:
        """Return structured source code. Must not write files or decide readiness."""


def load_programmer_model_config(path: Path | str | None = None) -> dict[str, str]:
    config_path = Path(path) if path is not None else DEFAULT_MODELS_PATH
    if not config_path.is_file():
        return {"provider": "mock", "model": "configurable-model-name"}
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    programmer = raw.get("programmer", {})
    return {
        "provider": str(programmer.get("provider", "mock")),
        "model": str(programmer.get("model", "configurable-model-name")),
    }
