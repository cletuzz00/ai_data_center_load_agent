"""OpenAI-compatible Summarizer LLM (Qwen / openai_compat)."""

from __future__ import annotations

from shared.llm.client import OpenAICompatClient
from shared.llm.config import RoleModelConfig, load_role_config
from shared.llm.parse import parse_model
from agents.summarizer.models import SummarizerGeneration


class QwenSummarizerLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("summarizer")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def summarize(self, prompt: str) -> SummarizerGeneration:
        return parse_model(self.client.complete(prompt), SummarizerGeneration)


OpenAICompatSummarizerLLM = QwenSummarizerLLM
