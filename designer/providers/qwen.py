"""OpenAI-compatible Designer LLM (Qwen and openai_compat)."""

from __future__ import annotations

from designer.models import DesignerGeneration
from llm.client import OpenAICompatClient
from llm.config import RoleModelConfig, load_role_config
from llm.parse import parse_model


class QwenDesignerLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("designer")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def design_tests(self, prompt: str) -> DesignerGeneration:
        return parse_model(self.client.complete(prompt), DesignerGeneration)


OpenAICompatDesignerLLM = QwenDesignerLLM
