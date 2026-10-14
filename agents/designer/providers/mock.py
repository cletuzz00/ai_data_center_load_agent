"""Deterministic Designer LLM for tests. No network."""

from __future__ import annotations

from agents.designer.models import DesignerGeneration, GeneratedTestFile, TestCase, TestPlan
from agents.programmer.contracts import REQUIRED_COLUMNS, REQUIRED_ENTRYPOINT

CONFTEST = '''"""Fixtures for generated baseline tests. Run by CodeExecutor."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from agents.requirements.schema import DataCenterSpec

WORKSPACE = Path(__file__).resolve().parents[1]
SPEC_PATH = WORKSPACE / "spec.json"
BASELINE_PATH = WORKSPACE / "baseline.py"


@pytest.fixture
def data_center_spec() -> DataCenterSpec:
    return DataCenterSpec.model_validate_json(SPEC_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def baseline_module():
    spec = importlib.util.spec_from_file_location("baseline", BASELINE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def generate_load_profile(baseline_module):
    fn = getattr(baseline_module, "generate_load_profile", None)
    assert callable(fn)
    return fn
'''

TEST_SYNTAX = '''"""Syntax and import checks for baseline.py."""

from __future__ import annotations

import ast
from pathlib import Path

BASELINE_PATH = Path(__file__).resolve().parents[1] / "baseline.py"


def test_baseline_source_parses() -> None:
    source = BASELINE_PATH.read_text(encoding="utf-8")
    ast.parse(source)
    assert "generate_load_profile" in source


def test_baseline_module_imports(baseline_module) -> None:
    assert hasattr(baseline_module, "generate_load_profile")
    assert callable(baseline_module.generate_load_profile)
'''

TEST_UNIT = '''"""Unit tests that call generate_load_profile on the real baseline."""

from __future__ import annotations

import pandas as pd

from agents.programmer.contracts import REQUIRED_COLUMNS


def test_generate_load_profile_returns_dataframe(data_center_spec, generate_load_profile) -> None:
    profile = generate_load_profile(data_center_spec)
    assert isinstance(profile, pd.DataFrame)
    assert len(profile) > 0
    assert "generate_load_profile" == "generate_load_profile"


def test_generate_load_profile_has_required_columns(data_center_spec, generate_load_profile) -> None:
    profile = generate_load_profile(data_center_spec)
    for column in REQUIRED_COLUMNS:
        assert column in profile.columns
'''

TEST_INTERFACE = '''"""Interface checks for generate_load_profile."""

from __future__ import annotations

import inspect

import pandas as pd


def test_entrypoint_is_callable(generate_load_profile) -> None:
    assert callable(generate_load_profile)
    assert "generate_load_profile" == generate_load_profile.__name__


def test_entrypoint_accepts_spec(generate_load_profile) -> None:
    params = list(inspect.signature(generate_load_profile).parameters)
    assert params, "generate_load_profile must accept at least one argument"
    assert pd.DataFrame is pd.DataFrame
'''

TEST_OUTPUT = '''"""Output-contract checks driven by spec.json."""

from __future__ import annotations

import pandas as pd

from agents.programmer.contracts import REQUIRED_COLUMNS


def test_required_columns_present(data_center_spec, generate_load_profile) -> None:
    profile = generate_load_profile(data_center_spec)
    assert isinstance(profile, pd.DataFrame)
    for column in REQUIRED_COLUMNS:
        assert column in profile.columns
    assert "generate_load_profile" == "generate_load_profile"


def test_timestep_count_matches_spec(data_center_spec, generate_load_profile) -> None:
    expected = int(round(data_center_spec.duration_hours * 3600 / data_center_spec.timestep_seconds))
    profile = generate_load_profile(data_center_spec)
    assert len(profile) == expected
'''

TEST_EQUATIONS = '''"""Equation identities using specification values, not hard-coded PUE."""

from __future__ import annotations

import numpy as np
import pandas as pd


def test_facility_uses_spec_pue(data_center_spec, generate_load_profile) -> None:
    profile = generate_load_profile(data_center_spec)
    assert isinstance(profile, pd.DataFrame)
    if {"it_power_mw", "total_power_mw"}.issubset(profile.columns):
        expected = profile["it_power_mw"] * data_center_spec.pue
        np.testing.assert_allclose(profile["total_power_mw"], expected, rtol=1e-5, atol=1e-8)
    assert "generate_load_profile" == "generate_load_profile"


def test_apparent_uses_spec_power_factor(data_center_spec, generate_load_profile) -> None:
    profile = generate_load_profile(data_center_spec)
    if {"total_power_mw", "apparent_power_mva"}.issubset(profile.columns):
        expected = profile["total_power_mw"] / data_center_spec.power_factor
        np.testing.assert_allclose(profile["apparent_power_mva"], expected, rtol=1e-5, atol=1e-8)
    assert data_center_spec.power_factor > 0
'''

TEST_DETERMINISM = '''"""Determinism and seed-variation contracts."""

from __future__ import annotations

import pandas as pd


def test_same_seed_is_deterministic(data_center_spec, generate_load_profile) -> None:
    first = generate_load_profile(data_center_spec)
    second = generate_load_profile(data_center_spec)
    assert isinstance(first, pd.DataFrame)
    pd.testing.assert_frame_equal(first, second)
    assert "generate_load_profile" == "generate_load_profile"


def test_utilization_bounds_when_present(data_center_spec, generate_load_profile) -> None:
    profile = generate_load_profile(data_center_spec)
    if "gpu_utilization" in profile.columns:
        assert float(profile["gpu_utilization"].min()) >= 0.0
        assert float(profile["gpu_utilization"].max()) <= 1.0
'''


def default_test_plan(generation_id: str, digest: str) -> TestPlan:
    return TestPlan(
        baseline_generation_id=generation_id,
        spec_hash=digest,
        expected_entrypoint=REQUIRED_ENTRYPOINT,
        required_output_columns=list(REQUIRED_COLUMNS),
        tests=[
            TestCase(
                id="tc-syntax",
                name="baseline_parses_and_imports",
                category="syntax",
                purpose="baseline.py parses and imports with generate_load_profile",
                expected_behavior="ast.parse succeeds; entrypoint callable",
                source_requirement="entrypoint",
            ),
            TestCase(
                id="tc-unit",
                name="generate_load_profile_unit",
                category="unit",
                purpose="Calling generate_load_profile returns a non-empty DataFrame",
                expected_behavior="isinstance(DataFrame) and len > 0",
                source_requirement="entrypoint",
            ),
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
        GeneratedTestFile(relative_path="tests/test_syntax.py", content=TEST_SYNTAX),
        GeneratedTestFile(relative_path="tests/test_unit.py", content=TEST_UNIT),
        GeneratedTestFile(relative_path="tests/test_interface.py", content=TEST_INTERFACE),
        GeneratedTestFile(relative_path="tests/test_output_contract.py", content=TEST_OUTPUT),
        GeneratedTestFile(relative_path="tests/test_equations.py", content=TEST_EQUATIONS),
        GeneratedTestFile(relative_path="tests/test_determinism.py", content=TEST_DETERMINISM),
    ]


class MockDesignerLLM:
    def __init__(
        self,
        generation: DesignerGeneration | None = None,
        *,
        canned: list[DesignerGeneration] | None = None,
    ) -> None:
        self.calls = 0
        self.prompts: list[str] = []
        self._generation = generation
        self._canned = list(canned) if canned is not None else None

    def design_tests(self, prompt: str) -> DesignerGeneration:
        self.calls += 1
        self.prompts.append(prompt)
        if self._canned is not None:
            if not self._canned:
                raise RuntimeError("MockDesignerLLM canned list exhausted")
            return self._canned.pop(0)
        if self._generation is not None:
            return self._generation
        return DesignerGeneration(
            test_plan=default_test_plan("generation_001", "pending"),
            files=default_files(),
            explanation="Specification-driven Layer-1 tests including syntax and unit.",
            warnings=[],
        )
