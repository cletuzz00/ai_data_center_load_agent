"""OpenAI-compatible Requirements LLM. No readiness decision."""

from __future__ import annotations

from shared.llm.client import OpenAICompatClient
from shared.llm.config import RoleModelConfig, load_role_config
from agents.requirements.communicator import parse_communicator_payload
from agents.requirements.llm import ground_power_extraction, parse_extraction_payload
from agents.requirements.providers import ExtractionFormatError
from agents.requirements.schema import CommunicatorReview, RequirementsExtraction


class OpenAICompatRequirementsLLM:
    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("requirements")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def extract_requirements(self, prompt: str) -> RequirementsExtraction:
        # A transport or API-envelope failure is not a formatting mistake by
        # the model. Only classify errors parsing the returned content.
        content = self.client.complete(prompt)
        try:
            extraction = parse_extraction_payload(content)
        except ValueError as exc:
            raise ExtractionFormatError(str(exc)) from exc
        return ground_power_extraction(extraction, prompt)


class OpenAICompatCommunicatorLLM:
    """Post-checklist clarification review. Shares requirements role config."""

    def __init__(
        self,
        client: OpenAICompatClient | None = None,
        config: RoleModelConfig | None = None,
    ) -> None:
        self.config = config or load_role_config("requirements")
        self.client = client or OpenAICompatClient.from_config(self.config)

    def review(self, prompt: str) -> CommunicatorReview:
        return parse_communicator_payload(self.client.complete(prompt))
