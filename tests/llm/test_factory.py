"""Factory selects mock vs OpenAI-compat without performing HTTP."""

from __future__ import annotations

from pathlib import Path

import pytest

from designer.providers.mock import MockDesignerLLM
from designer.providers.qwen import QwenDesignerLLM
from llm.config import RoleModelConfig
from llm.factory import (
    build_communicator_llm,
    build_designer_llm,
    build_programmer_llm,
    build_requirements_llm,
)
from programmer.providers.mock import MockProgrammerLLM
from programmer.providers.qwen import QwenProgrammerLLM
from requirements.communicator import MockCommunicatorLLM
from requirements.llm import MockRequirementsLLM
from requirements.providers.openai_compat import (
    OpenAICompatCommunicatorLLM,
    OpenAICompatRequirementsLLM,
)


def _write_models(path: Path, provider: str) -> Path:
    lines: list[str] = []
    for role in ("requirements", "programmer", "designer"):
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


@pytest.mark.parametrize("provider", ["openai_compat", "qwen"])
def test_factory_real_constructs_without_http(tmp_path: Path, provider: str) -> None:
    config = _write_models(tmp_path / "models.yaml", provider)
    requirements = build_requirements_llm(config)
    communicator = build_communicator_llm(config)
    programmer = build_programmer_llm(config)
    designer = build_designer_llm(config)
    assert isinstance(requirements, OpenAICompatRequirementsLLM)
    assert isinstance(communicator, OpenAICompatCommunicatorLLM)
    assert isinstance(programmer, QwenProgrammerLLM)
    assert isinstance(designer, QwenDesignerLLM)
    assert requirements.client.model == "unit-test-model"
    assert communicator.client.model == "unit-test-model"


def test_factory_unknown_provider() -> None:
    config = RoleModelConfig(role="requirements", provider="nope")
    with pytest.raises(ValueError, match="unknown requirements provider"):
        build_requirements_llm(config=config)
    with pytest.raises(ValueError, match="unknown communicator provider"):
        build_communicator_llm(config=config)
