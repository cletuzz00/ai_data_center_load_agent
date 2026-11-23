"""Designer suite contract checks for DataCenterSpec fixtures."""

from __future__ import annotations

from agents.designer.models import GeneratedTestFile
from agents.designer.providers.mock import CONFTEST, default_files
from agents.designer.suite_checks import validate_suite_contract


def test_mock_suite_passes_contract() -> None:
    assert validate_suite_contract(default_files()) == []


def test_rejects_dict_json_loads_spec_fixture() -> None:
    bad_conftest = '''
import json
from pathlib import Path
import pytest

SPEC_PATH = Path(__file__).resolve().parents[1] / "spec.json"

@pytest.fixture
def spec():
    return json.loads(SPEC_PATH.read_text(encoding="utf-8"))
'''
    files = [
        GeneratedTestFile(relative_path="tests/conftest.py", content=bad_conftest),
        GeneratedTestFile(
            relative_path="tests/test_unit.py",
            content=(
                "def test_non_empty(generate_load_profile, spec):\n"
                "    profile = generate_load_profile(spec)\n"
                "    assert len(profile) > 0\n"
            ),
        ),
    ]
    errors = validate_suite_contract(files)
    assert any("DataCenterSpec" in e for e in errors)
    assert any("data_center_spec" in e for e in errors)


def test_rejects_spec_copy_dict_pattern() -> None:
    files = [
        GeneratedTestFile(relative_path="tests/conftest.py", content=CONFTEST),
        GeneratedTestFile(
            relative_path="tests/test_determinism.py",
            content=(
                "def test_deterministic_output(generate_load_profile, data_center_spec):\n"
                "    spec_with_seed = data_center_spec  # placeholder\n"
                "    spec = {'random_seed': 42}\n"
                "    profile1 = generate_load_profile(spec.copy())\n"
            ),
        ),
    ]
    errors = validate_suite_contract(files)
    assert any("spec.copy()" in e for e in errors)


def test_rejects_dict_literal_call() -> None:
    files = [
        GeneratedTestFile(relative_path="tests/conftest.py", content=CONFTEST),
        GeneratedTestFile(
            relative_path="tests/test_unit.py",
            content=(
                "def test_bad(generate_load_profile):\n"
                "    profile = generate_load_profile({'gpu_idle_w': 1})\n"
            ),
        ),
    ]
    errors = validate_suite_contract(files)
    assert any("dict literal" in e for e in errors)


def test_rejects_cwd_relative_baseline_open() -> None:
    files = [
        GeneratedTestFile(relative_path="tests/conftest.py", content=CONFTEST),
        GeneratedTestFile(
            relative_path="tests/test_syntax.py",
            content=(
                "def test_baseline_parses():\n"
                "    with open('../baseline.py', 'r') as file:\n"
                "        source = file.read()\n"
                "    assert 'generate_load_profile' in source\n"
            ),
        ),
    ]
    errors = validate_suite_contract(files)
    assert any("../baseline.py" in e or "cwd-relative" in e for e in errors)


def test_rejects_brittle_time_seconds_float64_dtype() -> None:
    files = [
        GeneratedTestFile(relative_path="tests/conftest.py", content=CONFTEST),
        GeneratedTestFile(
            relative_path="tests/test_output_contract.py",
            content=(
                "import numpy as np\n"
                "import pandas as pd\n\n"
                "def test_output_contract(generate_load_profile, data_center_spec):\n"
                "    profile = generate_load_profile(data_center_spec)\n"
                "    assert profile.dtypes['time_seconds'] == np.float64\n"
            ),
        ),
    ]
    errors = validate_suite_contract(files)
    assert any("time_seconds" in e and "float64" in e for e in errors)


def test_accepts_numeric_time_seconds_dtype_check() -> None:
    files = [
        GeneratedTestFile(relative_path="tests/conftest.py", content=CONFTEST),
        GeneratedTestFile(
            relative_path="tests/test_output_contract.py",
            content=(
                "import numpy as np\n"
                "import pandas as pd\n\n"
                "def test_output_contract(generate_load_profile, data_center_spec):\n"
                "    profile = generate_load_profile(data_center_spec)\n"
                "    assert np.issubdtype(profile['time_seconds'].dtype, np.number)\n"
            ),
        ),
    ]
    assert validate_suite_contract(files) == []
