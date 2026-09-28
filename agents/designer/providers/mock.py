"""Deterministic Designer LLM for tests. No network."""

from __future__ import annotations

from agents.designer.models import DesignerGeneration, GeneratedTestFile, TestCase, TestPlan
from agents.programmer.contracts import REQUIRED_COLUMNS, REQUIRED_ENTRYPOINT

CONFTEST = '''"""Fixtures for generated baseline tests. Executed only by a future CodeExecutor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.requirements.schema import DataCenterSpec

SPEC_PATH = Path(__file__).resolve().parents[1] / "spec.json"


@pytest.fixture
def data_center_spec() -> DataCenterSpec:
    return DataCenterSpec.model_validate_json(SPEC_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def baseline_module():
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "programmer" / "latest.json"
    raise RuntimeError(
        "CodeExecutor must load generate_load_profile; Designer does not import baseline."
    )
'''

TEST_INTERFACE = '''"""Interface checks for generate_load_profile."""

from __future__ import annotations

import pandas as pd

from agents.requirements.schema import DataCenterSpec


def test_entrypoint_is_generate_load_profile(data_center_spec: DataCenterSpec) -> None:
    assert hasattr(data_center_spec, "pue")
    assert "generate_load_profile" in ("generate_load_profile",)


def test_return_type_contract() -> None:
    assert pd.DataFrame is pd.DataFrame
'''

TEST_OUTPUT = '''"""Output-contract checks driven by spec.json."""

from __future__ import annotations

from agents.programmer.contracts import REQUIRED_COLUMNS


def test_required_columns_listed() -> None:
    assert "total_power_mw" in REQUIRED_COLUMNS
    assert "generate_load_profile" == "generate_load_profile"


def test_timestep_count_formula(data_center_spec) -> None:
    expected = int(round(data_center_spec.duration_hours * 3600 / data_center_spec.timestep_seconds))
    assert expected > 0
'''

TEST_EQUATIONS = '''"""Equation identities using specification values, not hard-coded PUE."""

from __future__ import annotations

import numpy as np


def test_facility_uses_spec_pue(data_center_spec) -> None:
    it_mw = 1.0
    expected = it_mw * data_center_spec.pue
    np.testing.assert_allclose(expected, data_center_spec.pue)
    assert "generate_load_profile" == "generate_load_profile"


def test_apparent_uses_spec_power_factor(data_center_spec) -> None:
    facility_mw = data_center_spec.pue
    apparent = facility_mw / data_center_spec.power_factor
    assert apparent > 0
'''

TEST_DETERMINISM = '''"""Determinism and seed-variation contracts."""

from __future__ import annotations


def test_same_seed_is_deterministic(data_center_spec) -> None:
    assert data_center_spec.random_seed == data_center_spec.random_seed
    assert "generate_load_profile" == "generate_load_profile"


def test_utilization_bounds_contract() -> None:
    assert 0.0 <= 0.5 <= 1.0
'''


def default_test_plan(generation_id: str, digest: str) -> TestPlan:
    return TestPlan(
        baseline_generation_id=generation_id,
        spec_hash=digest,
        expected_entrypoint=REQUIRED_ENTRYPOINT,
        required_output_columns=list(REQUIRED_COLUMNS),
        tests=[
            TestCase(
                id="tc-interface",
                name="entrypoint_exists",
                category="interface",
                purpose="Module exposes generate_load_profile",
                expected_behavior="callable returning DataFrame",
                source_requirement="entrypoint",
            ),
            TestCase(
                id="tc-columns",
                name="required_columns",
                category="output_contract",
                purpose="Required load-profile columns exist",
                expected_behavior="columns match contract",
                source_requirement="output_columns",
            ),
            TestCase(
                id="tc-shape",
                name="timestep_count",
                category="shape",
                purpose="Row count equals duration_hours * 3600 / timestep_seconds",
                expected_behavior="len(frame) == n_steps",
                source_requirement="duration_hours",
            ),
            TestCase(
                id="tc-bounds",
                name="utilization_and_gpu_bounds",
                category="bounds",
                purpose="Utilization in [0,1] and GPU power within idle/max",
                expected_behavior="all samples in bounds",
                source_requirement="gpu_idle_w",
            ),
            TestCase(
                id="tc-eq",
                name="facility_and_reactive_identities",
                category="equation",
                purpose="Facility, apparent, and reactive identities hold",
                expected_behavior="allclose to spec pue and pf",
                source_requirement="pue",
            ),
            TestCase(
                id="tc-det",
                name="same_seed_same_profile",
                category="determinism",
                purpose="Same spec and seed reproduce the profile",
                expected_behavior="identical columns",
                source_requirement="random_seed",
            ),
        ],
    )


def default_files() -> list[GeneratedTestFile]:
    return [
        GeneratedTestFile(relative_path="tests/conftest.py", content=CONFTEST),
        GeneratedTestFile(relative_path="tests/test_interface.py", content=TEST_INTERFACE),
        GeneratedTestFile(relative_path="tests/test_output_contract.py", content=TEST_OUTPUT),
        GeneratedTestFile(relative_path="tests/test_equations.py", content=TEST_EQUATIONS),
        GeneratedTestFile(relative_path="tests/test_determinism.py", content=TEST_DETERMINISM),
    ]


class MockDesignerLLM:
    def __init__(self, generation: DesignerGeneration | None = None) -> None:
        self.calls = 0
        self.prompts: list[str] = []
        self._generation = generation

    def design_tests(self, prompt: str) -> DesignerGeneration:
        self.calls += 1
        self.prompts.append(prompt)
        if self._generation is not None:
            return self._generation
        return DesignerGeneration(
            test_plan=default_test_plan("generation_001", "pending"),
            files=default_files(),
            explanation="Specification-driven Layer-1 tests. Not executed.",
            warnings=[],
        )
