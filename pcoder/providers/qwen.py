"""OpenAI-compatible PCoder LLM."""

from __future__ import annotations

from llm.client import OpenAICompatClient
from llm.config import RoleModelConfig, load_role_config
from llm.parse import parse_model
from pcoder.models import PCoderGeneration


class QwenPCoderLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("pcoder")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def generate_improved_code(self, prompt: str) -> PCoderGeneration:
        return parse_model(self.client.complete(prompt), PCoderGeneration)


OpenAICompatPCoderLLM = QwenPCoderLLM
