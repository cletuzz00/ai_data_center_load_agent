"""OpenAI-compatible Requirements LLM. No readiness decision."""

from __future__ import annotations

from llm.client import OpenAICompatClient
from llm.config import RoleModelConfig, load_role_config
from requirements.llm import parse_extraction_payload
from requirements.schema import RequirementsExtraction


class OpenAICompatRequirementsLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("requirements")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def extract_requirements(self, prompt: str) -> RequirementsExtraction:
        return parse_extraction_payload(self.client.complete(prompt))
