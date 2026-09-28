"""Judge LLM protocol and config helper."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from agents.judge.models import JudgeLLMResponse
from shared.llm.config import RoleModelConfig, load_role_config


class JudgeLLM(Protocol):
    def evaluate_candidate(self, prompt: str) -> JudgeLLMResponse:
        """Return structured qualitative assessment. Must not decide hard gates."""


def load_judge_model_config(path: Path | str | None = None) -> RoleModelConfig:
    return load_role_config("judge", path)
