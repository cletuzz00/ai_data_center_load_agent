"""Analyzer LLM protocol and config helper."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from agents.analyzer.models import AnalyzerLLMResponse
from shared.llm.config import RoleModelConfig, load_role_config


class AnalyzerLLM(Protocol):
    def analyze(self, prompt: str) -> AnalyzerLLMResponse:
        """Return structured diagnosis. Must not write replacement source code."""


def load_analyzer_model_config(path: Path | str | None = None) -> RoleModelConfig:
    return load_role_config("analyzer", path)
