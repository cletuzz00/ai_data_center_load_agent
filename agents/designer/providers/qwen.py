"""OpenAI-compatible Designer LLM (Qwen and openai_compat)."""

from __future__ import annotations

from agents.designer.models import DesignerGeneration
from agents.designer.normalize import normalize_designer_payload
from shared.llm.client import OpenAICompatClient
from shared.llm.config import RoleModelConfig, load_role_config
from shared.llm.parse import parse_json_object


class QwenDesignerLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("designer")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def design_tests(self, prompt: str) -> DesignerGeneration:
        payload = normalize_designer_payload(parse_json_object(self.client.complete(prompt)))
        return DesignerGeneration.model_validate(payload)


OpenAICompatDesignerLLM = QwenDesignerLLM
