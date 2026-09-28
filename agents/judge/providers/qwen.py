"""OpenAI-compatible Judge LLM (Qwen / openai_compat)."""

from __future__ import annotations

from agents.judge.models import JudgeLLMResponse
from shared.llm.client import OpenAICompatClient
from shared.llm.config import RoleModelConfig, load_role_config
from shared.llm.parse import parse_model


class QwenJudgeLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("judge")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def evaluate_candidate(self, prompt: str) -> JudgeLLMResponse:
        return parse_model(self.client.complete(prompt), JudgeLLMResponse)


OpenAICompatJudgeLLM = QwenJudgeLLM
