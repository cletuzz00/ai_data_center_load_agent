"""Programmer LLM protocol and config loading."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from shared.llm.config import load_role_config
from agents.programmer.models import ProgrammerGeneration


class ProgrammerLLM(Protocol):
    def generate_program(self, prompt: str) -> ProgrammerGeneration:
        """Return structured source code. Must not write files or decide readiness."""


def load_programmer_model_config(path: Path | str | None = None) -> dict[str, str]:
    config = load_role_config("programmer", path)
    return {"provider": config.provider, "model": config.model}
