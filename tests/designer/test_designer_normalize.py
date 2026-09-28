"""Designer LLM payload normalization."""

from __future__ import annotations

from agents.designer.models import DesignerGeneration
from agents.designer.normalize import normalize_designer_payload
from agents.designer.providers.qwen import QwenDesignerLLM


def test_normalize_category_string_map() -> None:
    payload = {
        "test_plan": {
            "interface": "Verify entrypoint exists",
            "output_contract": "Ensure DataFrame columns",
            "bounds": "Check utilization bounds",
            "equation": "Validate PUE identity",
            "determinism": "Confirm same seed matches",
        },
        "explanation": "summary only",
    }
    normalized = normalize_designer_payload(payload)
    generation = DesignerGeneration.model_validate(normalized)
    categories = {case.category for case in generation.test_plan.tests}
    assert categories == {
        "interface",
        "output_contract",
        "bounds",
        "equation",
        "determinism",
    }
    assert generation.test_plan.baseline_generation_id == "pending"
    assert generation.test_plan.spec_hash == "pending"
    assert generation.files == []


def test_normalize_files_dict_map() -> None:
    payload = {
        "test_plan": {
            "baseline_generation_id": "generation_001",
            "spec_hash": "abc",
            "tests": [],
        },
        "files": {"tests/test_interface.py": "def test_ok():\n    assert True\n"},
    }
    generation = DesignerGeneration.model_validate(normalize_designer_payload(payload))
    assert generation.files[0].relative_path == "tests/test_interface.py"
    assert "assert True" in generation.files[0].content


def test_designer_provider_accepts_category_map() -> None:
    class _FakeClient:
        def complete(self, prompt: str) -> str:
            return """
            {
              "test_plan": {
                "interface": "Verify that generate_load_profile exists",
                "output_contract": "Check required columns",
                "bounds": "Utilization in [0,1]",
                "equation": "facility = it * pue",
                "determinism": "Same seed identical"
              },
              "files": [
                {
                  "relative_path": "tests/test_interface.py",
                  "content": "def test_generate_load_profile():\\n    assert True\\n"
                }
              ]
            }
            """

    generation = QwenDesignerLLM(client=_FakeClient()).design_tests("design")
    assert len(generation.test_plan.tests) == 5
    assert generation.files[0].relative_path == "tests/test_interface.py"
