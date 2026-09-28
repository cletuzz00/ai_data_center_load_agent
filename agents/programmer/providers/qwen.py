"""OpenAI-compatible Programmer LLM (Qwen and openai_compat)."""

from __future__ import annotations

from shared.llm.client import OpenAICompatClient
from shared.llm.config import RoleModelConfig, load_role_config
from shared.llm.parse import parse_model
from agents.programmer.models import ProgrammerGeneration


class QwenProgrammerLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("programmer")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def generate_program(self, prompt: str) -> ProgrammerGeneration:
        return parse_model(self.client.complete(prompt), ProgrammerGeneration)


OpenAICompatProgrammerLLM = QwenProgrammerLLM
