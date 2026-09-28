"""Real providers parse mocked client text. No HTTP."""

from __future__ import annotations

from agents.designer.providers.qwen import QwenDesignerLLM
from agents.programmer.providers.qwen import QwenProgrammerLLM
from agents.requirements.providers.openai_compat import OpenAICompatRequirementsLLM


class _FakeClient:
    def __init__(self, text: str) -> None:
        self.text = text
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.text


def test_requirements_provider_parses_generation() -> None:
    client = _FakeClient('{"extracted_fields": {"pue": 1.2}, "ready": true}')
    llm = OpenAICompatRequirementsLLM(client=client)
    extraction = llm.extract_requirements("prompt")
    assert extraction.extracted_fields["pue"] == 1.2
    assert client.prompts == ["prompt"]


def test_programmer_provider_parses_generation() -> None:
    client = _FakeClient(
        '```json\n{"source_code": "x = 1\\n", "entrypoint": "generate_load_profile"}\n```'
    )
    llm = QwenProgrammerLLM(client=client)
    generation = llm.generate_program("write code")
    assert generation.source_code == "x = 1\n"
    assert generation.entrypoint == "generate_load_profile"


def test_designer_provider_parses_generation() -> None:
    client = _FakeClient(
        """
        {
          "test_plan": {
            "baseline_generation_id": "generation_001",
            "spec_hash": "abc",
            "tests": []
          },
          "files": [{"relative_path": "tests/test_interface.py", "content": "def test_ok():\\n    assert True\\n"}],
          "explanation": "ok"
        }
        """
    )
    llm = QwenDesignerLLM(client=client)
    generation = llm.design_tests("design")
    assert generation.test_plan.spec_hash == "abc"
    assert generation.files[0].relative_path == "tests/test_interface.py"
