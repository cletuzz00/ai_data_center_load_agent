"""PCoder LLM protocol and config helper."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from shared.llm.config import RoleModelConfig, load_role_config
from agents.pcoder.models import PCoderGeneration


class PCoderLLM(Protocol):
    def generate_improved_code(self, prompt: str) -> PCoderGeneration:
        """Return improved full-file source. Must not write files or execute code."""


def load_pcoder_model_config(path: Path | str | None = None) -> RoleModelConfig:
    return load_role_config("pcoder", path)
