"""Designer LLM payload normalization."""

from __future__ import annotations

from agents.designer.models import DesignerGeneration, GeneratedTestFile
from agents.designer.normalize import (
    normalize_designer_payload,
    soften_suite_time_dtype_asserts,
    soften_time_seconds_dtype_asserts,
)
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


def test_normalize_remaps_bounds_mistagged_as_output_contract() -> None:
    payload = {
        "test_plan": {
            "baseline_generation_id": "generation_001",
            "spec_hash": "abc",
            "tests": [
                {
                    "id": "tc-output_contract-1",
                    "name": "time_seconds_monotonic",
                    "category": "output_contract",
                    "purpose": "time_seconds column is monotonic",
                    "expected_behavior": "monotonic increasing time_seconds",
                    "blocking": True,
                },
                {
                    "id": "tc-output_contract-2",
                    "name": "utilization_bounds",
                    "category": "output_contract",
                    "purpose": "gpu_utilization values are within [0, 1]",
                    "expected_behavior": "0 <= gpu_utilization <= 1",
                    "blocking": True,
                },
                {
                    "id": "tc-output_contract-3",
                    "name": "gpu_power_bounds",
                    "category": "output_contract",
                    "purpose": "gpu_power_w values are within [gpu_idle_w, gpu_max_w]",
                    "expected_behavior": "gpu_idle_w <= gpu_power_w <= gpu_max_w",
                    "blocking": True,
                },
            ],
        },
        "files": [],
    }
    generation = DesignerGeneration.model_validate(normalize_designer_payload(payload))
    by_name = {case.name: case.category for case in generation.test_plan.tests}
    assert by_name["time_seconds_monotonic"] == "output_contract"
    assert by_name["utilization_bounds"] == "bounds"
    assert by_name["gpu_power_bounds"] == "bounds"


def test_soften_time_seconds_dtype_asserts_rewrites_float64() -> None:
    src = (
        "import pandas as pd\n\n"
        "def test_output_contract(generate_load_profile, data_center_spec):\n"
        "    profile = generate_load_profile(data_center_spec)\n"
        "    assert profile.dtypes[\"time_seconds\"] == np.float64\n"
        "    assert profile.dtypes[\"total_power_mw\"] == np.float64\n"
    )
    out = soften_time_seconds_dtype_asserts(src)
    assert 'np.issubdtype(profile["time_seconds"].dtype, np.number)' in out
    assert 'profile.dtypes["time_seconds"] == np.float64' not in out
    assert 'profile.dtypes["total_power_mw"] == np.float64' in out
    assert "import numpy as np" in out


def test_soften_suite_applies_to_files() -> None:
    files = [
        GeneratedTestFile(
            relative_path="tests/test_unit.py",
            content=(
                "def test_unit_check(generate_load_profile, data_center_spec):\n"
                "    profile = generate_load_profile(data_center_spec)\n"
                "    assert profile['time_seconds'].dtype == np.float64\n"
            ),
        )
    ]
    softened = soften_suite_time_dtype_asserts(files)
    assert 'np.issubdtype(profile["time_seconds"].dtype, np.number)' in softened[0].content


def test_normalize_payload_softens_file_contents() -> None:
    payload = {
        "test_plan": {
            "baseline_generation_id": "generation_001",
            "spec_hash": "abc",
            "tests": [],
        },
        "files": [
            {
                "relative_path": "tests/test_output_contract.py",
                "content": (
                    "import numpy as np\n"
                    "assert profile.dtypes['time_seconds'] == np.float64\n"
                ),
            }
        ],
    }
    generation = DesignerGeneration.model_validate(normalize_designer_payload(payload))
    assert 'np.issubdtype(profile["time_seconds"].dtype, np.number)' in generation.files[0].content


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
