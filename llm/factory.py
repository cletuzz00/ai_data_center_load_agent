"""Build role LLMs from config. Constructors do not perform HTTP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from llm.client import OpenAICompatClient
from llm.config import MOCK_PROVIDERS, REAL_PROVIDERS, RoleModelConfig, load_role_config


def build_requirements_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> Any:
    from requirements.llm import MockRequirementsLLM
    from requirements.providers.openai_compat import OpenAICompatRequirementsLLM

    cfg = config or load_role_config("requirements", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockRequirementsLLM()
    if provider in REAL_PROVIDERS:
        return OpenAICompatRequirementsLLM(client=client, config=cfg)
    raise ValueError(f"unknown requirements provider: {cfg.provider}")


def build_communicator_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> Any:
    """Reuse the requirements role config; mock returns NO_QUESTIONS."""
    from requirements.communicator import MockCommunicatorLLM
    from requirements.providers.openai_compat import OpenAICompatCommunicatorLLM

    cfg = config or load_role_config("requirements", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockCommunicatorLLM()
    if provider in REAL_PROVIDERS:
        return OpenAICompatCommunicatorLLM(client=client, config=cfg)
    raise ValueError(f"unknown communicator provider: {cfg.provider}")


def build_programmer_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> Any:
    from programmer.providers.mock import MockProgrammerLLM
    from programmer.providers.qwen import QwenProgrammerLLM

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
) -> Any:
    from designer.providers.mock import MockDesignerLLM
    from designer.providers.qwen import QwenDesignerLLM

    cfg = config or load_role_config("designer", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockDesignerLLM()
    if provider in REAL_PROVIDERS:
        return QwenDesignerLLM(client=client, config=cfg)
    raise ValueError(f"unknown designer provider: {cfg.provider}")


def build_judge_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> Any:
    from judge.providers.mock import MockJudgeLLM
    from judge.providers.qwen import QwenJudgeLLM

    cfg = config or load_role_config("judge", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockJudgeLLM()
    if provider in REAL_PROVIDERS:
        return QwenJudgeLLM(client=client, config=cfg)
    raise ValueError(f"unknown judge provider: {cfg.provider}")


def build_analyzer_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> Any:
    from analyzer.providers.mock import MockAnalyzerLLM
    from analyzer.providers.qwen import QwenAnalyzerLLM

    cfg = config or load_role_config("analyzer", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockAnalyzerLLM()
    if provider in REAL_PROVIDERS:
        return QwenAnalyzerLLM(client=client, config=cfg)
    raise ValueError(f"unknown analyzer provider: {cfg.provider}")


def build_pcoder_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> Any:
    from pcoder.providers.mock import MockPCoderLLM
    from pcoder.providers.qwen import QwenPCoderLLM

    cfg = config or load_role_config("pcoder", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockPCoderLLM()
    if provider in REAL_PROVIDERS:
        return QwenPCoderLLM(client=client, config=cfg)
    raise ValueError(f"unknown pcoder provider: {cfg.provider}")


def build_summarizer_llm(
    path: Path | str | None = None,
    *,
    config: RoleModelConfig | None = None,
    client: OpenAICompatClient | None = None,
) -> Any:
    from summarizer.providers.mock import MockSummarizerLLM
    from summarizer.providers.qwen import QwenSummarizerLLM

    cfg = config or load_role_config("summarizer", path)
    provider = cfg.normalized_provider
    if provider in MOCK_PROVIDERS:
        return MockSummarizerLLM()
    if provider in REAL_PROVIDERS:
        return QwenSummarizerLLM(client=client, config=cfg)
    raise ValueError(f"unknown summarizer provider: {cfg.provider}")
