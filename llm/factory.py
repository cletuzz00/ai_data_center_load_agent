"""Build role LLMs from config. Constructors do not perform HTTP."""

from __future__ import annotations

from pathlib import Path

from designer.providers.mock import MockDesignerLLM
from designer.providers.qwen import QwenDesignerLLM
from llm.client import OpenAICompatClient
from llm.config import MOCK_PROVIDERS, REAL_PROVIDERS, RoleModelConfig, load_role_config
from programmer.providers.mock import MockProgrammerLLM
from programmer.providers.qwen import QwenProgrammerLLM
from requirements.llm import MockRequirementsLLM
from requirements.providers.openai_compat import OpenAICompatRequirementsLLM


def build_requirements_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> MockRequirementsLLM | OpenAICompatRequirementsLLM:
    cfg = config or load_role_config("requirements", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockRequirementsLLM()
    if provider in REAL_PROVIDERS:
        return OpenAICompatRequirementsLLM(client=client, config=cfg)
    raise ValueError(f"unknown requirements provider: {cfg.provider}")


def build_programmer_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> MockProgrammerLLM | QwenProgrammerLLM:
    cfg = config or load_role_config("programmer", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockProgrammerLLM()
    if provider in REAL_PROVIDERS:
        return QwenProgrammerLLM(client=client, config=cfg)
    raise ValueError(f"unknown programmer provider: {cfg.provider}")


def build_designer_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> MockDesignerLLM | QwenDesignerLLM:
    cfg = config or load_role_config("designer", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockDesignerLLM()
    if provider in REAL_PROVIDERS:
        return QwenDesignerLLM(client=client, config=cfg)
    raise ValueError(f"unknown designer provider: {cfg.provider}")
