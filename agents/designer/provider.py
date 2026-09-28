"""Designer LLM protocol and config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from agents.designer.models import DesignerGeneration
from shared.llm.config import load_role_config


class DesignerLLM(Protocol):
    def design_tests(self, prompt: str) -> DesignerGeneration:
        """Return a structured test plan and files. Must not execute code."""


def load_designer_model_config(path: Path | str | None = None) -> dict[str, str]:
    config = load_role_config("designer", path)
    return {"provider": config.provider, "model": config.model}
