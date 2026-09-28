"""OpenAI-compatible Analyzer LLM."""

from __future__ import annotations

from agents.analyzer.models import AnalyzerLLMResponse
from shared.llm.client import OpenAICompatClient
from shared.llm.config import RoleModelConfig, load_role_config
from shared.llm.parse import parse_model


class QwenAnalyzerLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("analyzer")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def analyze(self, prompt: str) -> AnalyzerLLMResponse:
        return parse_model(self.client.complete(prompt), AnalyzerLLMResponse)


OpenAICompatAnalyzerLLM = QwenAnalyzerLLM
