"""Factory selects mock vs OpenAI-compat without performing HTTP."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.analyzer.providers.mock import MockAnalyzerLLM
from agents.analyzer.providers.qwen import QwenAnalyzerLLM
from agents.designer.providers.mock import MockDesignerLLM
from agents.designer.providers.qwen import QwenDesignerLLM
from shared.llm.config import RoleModelConfig
from shared.llm.factory import (
    build_analyzer_llm,
    build_communicator_llm,
    build_designer_llm,
    build_judge_llm,
    build_pcoder_llm,
    build_programmer_llm,
    build_requirements_llm,
    build_summarizer_llm,
)
from agents.pcoder.providers.mock import MockPCoderLLM
from agents.pcoder.providers.qwen import QwenPCoderLLM
from agents.programmer.providers.mock import MockProgrammerLLM
from agents.programmer.providers.qwen import QwenProgrammerLLM
from agents.requirements.communicator import MockCommunicatorLLM
from agents.requirements.llm import MockRequirementsLLM
from agents.requirements.providers.openai_compat import (
    OpenAICompatCommunicatorLLM,
    OpenAICompatRequirementsLLM,
)
from agents.judge.providers.mock import MockJudgeLLM
from agents.judge.providers.qwen import QwenJudgeLLM
from agents.summarizer.providers.mock import MockSummarizerLLM
from agents.summarizer.providers.qwen import QwenSummarizerLLM


def _write_models(path: Path, provider: str) -> Path:
    lines: list[str] = []
    for role in (
        "requirements",
        "programmer",
        "designer",
        "judge",
        "analyzer",
        "pcoder",
        "summarizer",
    ):
        lines.extend(
            [
                f"{role}:",
                f"  provider: {provider}",
                "  model: unit-test-model",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_factory_mock_from_yaml(tmp_path: Path) -> None:
    config = _write_models(tmp_path / "models.yaml", "mock")
    assert isinstance(build_requirements_llm(config), MockRequirementsLLM)
    assert isinstance(build_communicator_llm(config), MockCommunicatorLLM)
    assert isinstance(build_programmer_llm(config), MockProgrammerLLM)
    assert isinstance(build_designer_llm(config), MockDesignerLLM)
    assert isinstance(build_judge_llm(config), MockJudgeLLM)
    assert isinstance(build_analyzer_llm(config), MockAnalyzerLLM)
    assert isinstance(build_pcoder_llm(config), MockPCoderLLM)
    assert isinstance(build_summarizer_llm(config), MockSummarizerLLM)


@pytest.mark.parametrize("provider", ["openai_compat", "qwen"])
def test_factory_real_constructs_without_http(tmp_path: Path, provider: str) -> None:
    config = _write_models(tmp_path / "models.yaml", provider)
    requirements = build_requirements_llm(config)
    communicator = build_communicator_llm(config)
    programmer = build_programmer_llm(config)
    designer = build_designer_llm(config)
    judge = build_judge_llm(config)
    analyzer = build_analyzer_llm(config)
    pcoder = build_pcoder_llm(config)
    summarizer = build_summarizer_llm(config)
    assert isinstance(requirements, OpenAICompatRequirementsLLM)
    assert isinstance(communicator, OpenAICompatCommunicatorLLM)
    assert isinstance(programmer, QwenProgrammerLLM)
    assert isinstance(designer, QwenDesignerLLM)
    assert isinstance(judge, QwenJudgeLLM)
    assert isinstance(analyzer, QwenAnalyzerLLM)
    assert isinstance(pcoder, QwenPCoderLLM)
    assert isinstance(summarizer, QwenSummarizerLLM)
    assert requirements.client.model == "unit-test-model"
    assert communicator.client.model == "unit-test-model"
    assert judge.client.model == "unit-test-model"
    assert analyzer.client.model == "unit-test-model"
    assert pcoder.client.model == "unit-test-model"
    assert summarizer.client.model == "unit-test-model"


def test_factory_unknown_provider() -> None:
    config = RoleModelConfig(role="requirements", provider="nope")
    with pytest.raises(ValueError, match="unknown requirements provider"):
        build_requirements_llm(config=config)
    with pytest.raises(ValueError, match="unknown communicator provider"):
        build_communicator_llm(config=config)
    with pytest.raises(ValueError, match="unknown judge provider"):
        build_judge_llm(config=RoleModelConfig(role="judge", provider="nope"))
    with pytest.raises(ValueError, match="unknown analyzer provider"):
        build_analyzer_llm(config=RoleModelConfig(role="analyzer", provider="nope"))
    with pytest.raises(ValueError, match="unknown pcoder provider"):
        build_pcoder_llm(config=RoleModelConfig(role="pcoder", provider="nope"))
    with pytest.raises(ValueError, match="unknown summarizer provider"):
        build_summarizer_llm(config=RoleModelConfig(role="summarizer", provider="nope"))
