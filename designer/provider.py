"""Designer LLM protocol and config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import yaml

from designer.models import DesignerGeneration

DEFAULT_MODELS_PATH = Path("config/models.yaml")


class DesignerLLM(Protocol):
    def design_tests(self, prompt: str) -> DesignerGeneration:
        """Return a structured test plan and files. Must not execute code."""


def load_designer_model_config(path: Path | str | None = None) -> dict[str, str]:
    config_path = Path(path) if path is not None else DEFAULT_MODELS_PATH
    if not config_path.is_file():
        return {"provider": "mock", "model": "configurable-model-name"}
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    designer = raw.get("designer", {})
    return {
        "provider": str(designer.get("provider", "mock")),
        "model": str(designer.get("model", "configurable-model-name")),
    }
