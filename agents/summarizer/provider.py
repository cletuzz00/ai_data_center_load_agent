"""SummarizerLLM protocol and model-config helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from shared.llm.config import RoleModelConfig, load_role_config
from agents.summarizer.models import SummarizerGeneration


class SummarizerLLM(Protocol):
    def summarize(self, prompt: str) -> SummarizerGeneration:
        """Return narrative-only generation fields."""


def load_summarizer_model_config(path: Path | str | None = None) -> RoleModelConfig:
    return load_role_config("summarizer", path)
