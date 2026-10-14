"""Designer Agent tests A-K. No network. No execution of baseline.py."""

from __future__ import annotations

from pathlib import Path

from agents.designer.agent import DesignerAgent
from agents.designer.models import DesignerGeneration, GeneratedTestFile
from agents.designer.providers.mock import MockDesignerLLM, default_test_plan
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec


def ready_spec(**overrides: object) -> DataCenterSpec:
    payload = {
        "site_capacity_mw": 100,
        "number_of_servers": 10_000,
        "gpus_per_server": 8,
        "gpu_idle_w": 100,
        "gpu_max_w": 700,
        "cpu_power_w": 300,
        "memory_power_w": 150,
        "other_server_power_w": 100,
        "psu_efficiency": 0.95,
        "pue": 1.2,
        "power_factor": 0.95,
        "cooling_fraction_of_overhead": 0.85,
        "workload_type": "training",
        "duration_hours": 24,
        "timestep_seconds": 60,
        "random_seed": 42,
    }
    payload.update(overrides)
    return DataCenterSpec.model_validate(payload)


def generated_programmer(spec: DataCenterSpec, *, status: str = "generated") -> ProgrammerResult:
    return ProgrammerResult(
        run_id="prog",
        generation_id="generation_001",
        status=status,  # type: ignore[arg-type]
        source_code="def generate_load_profile(spec):\n    return None\n",
        output_file="baseline.py",
        generation_metadata={"spec_hash": spec_hash(spec), "spec_revision": 3},
        entrypoint="generate_load_profile",
    )


def test_a_incomplete_programmer_result(tmp_path: Path) -> None:
    spec = ready_spec()
    llm = MockDesignerLLM()
    agent = DesignerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-a")
    result = agent.design(spec, generated_programmer(spec, status="generation_failed"), "def x():\n    return 1\n")
    assert result.status == "design_failed"
    assert llm.calls == 0
    assert not (tmp_path / "case-a" / "designer" / "latest.json").exists()


def test_b_valid_baseline(tmp_path: Path) -> None:
    spec = ready_spec()
    llm = MockDesignerLLM()
    agent = DesignerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-b")
    result = agent.design(spec, generated_programmer(spec), "def generate_load_profile(spec):\n    return None\n")
    assert llm.calls == 1
    assert result.status == "designed"
    design_tests = tmp_path / "case-b" / "designer" / "design_001" / "tests"
    assert (tmp_path / "case-b" / "designer" / "design_001" / "test_plan.json").is_file()
    assert (design_tests / "test_interface.py").is_file()
    assert (design_tests / "test_syntax.py").is_file()
    assert (design_tests / "test_unit.py").is_file()
    categories = {case.category for case in result.test_plan.tests}
    assert "syntax" in categories
    assert "unit" in categories


def test_c_spec_hash_mismatch(tmp_path: Path) -> None:
    spec = ready_spec()
    programmer = generated_programmer(spec)
    programmer.generation_metadata["spec_hash"] = "not-the-hash"
    llm = MockDesignerLLM()
    agent = DesignerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-c")
    result = agent.design(spec, programmer, programmer.source_code)
    assert result.status == "design_failed"
    assert llm.calls == 0


def test_d_invalid_generated_syntax(tmp_path: Path) -> None:
    spec = ready_spec()
    bad = DesignerGeneration(
        test_plan=default_test_plan("generation_001", spec_hash(spec)),
        files=[GeneratedTestFile(relative_path="tests/test_interface.py", content="def broken(")],
    )
    llm = MockDesignerLLM(generation=bad)
    agent = DesignerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-d")
    result = agent.design(spec, generated_programmer(spec), "def generate_load_profile(spec):\n    return None\n")
    assert result.status == "design_failed"
    assert llm.calls == 3
    assert not (tmp_path / "case-d" / "designer" / "latest.json").exists()


def test_e_path_traversal_from_llm(tmp_path: Path) -> None:
    spec = ready_spec()
    evil = DesignerGeneration(
        test_plan=default_test_plan("generation_001", spec_hash(spec)),
        files=[GeneratedTestFile(relative_path="../../some_file.py", content="x = 1\n")],
    )
    llm = MockDesignerLLM(generation=evil)
    agent = DesignerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-e")
    result = agent.design(spec, generated_programmer(spec), "def generate_load_profile(spec):\n    return None\n")
    assert result.status == "design_failed"
    assert llm.calls == 3
    assert not (tmp_path / "some_file.py").exists()


def test_g_baseline_side_effect_not_executed(tmp_path: Path) -> None:
    marker = tmp_path / "side_effect.txt"
    baseline = (
        f"from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('executed')\n"
        f"def generate_load_profile(spec):\n    return None\n"
    )
    spec = ready_spec()
    agent = DesignerAgent(llm=MockDesignerLLM(), runs_dir=str(tmp_path), run_id="case-g")
    result = agent.design(spec, generated_programmer(spec), baseline)
    assert result.status == "designed"
    assert not marker.exists()


def test_h_required_categories(tmp_path: Path) -> None:
    spec = ready_spec()
    result = DesignerAgent(
        llm=MockDesignerLLM(),
        runs_dir=str(tmp_path),
        run_id="case-h",
    ).design(spec, generated_programmer(spec), "def generate_load_profile(spec):\n    return None\n")
    categories = {case.category for case in result.test_plan.tests}
    assert {
        "syntax",
        "unit",
        "interface",
        "output_contract",
        "bounds",
        "equation",
        "determinism",
    } <= categories


def test_h2_missing_syntax_unit_files_fails(tmp_path: Path) -> None:
    """Incomplete suites without syntax/unit files are rejected."""
    from agents.designer.providers.mock import default_files

    spec = ready_spec()
    incomplete = [
        f
        for f in default_files()
        if f.relative_path not in {"tests/test_syntax.py", "tests/test_unit.py"}
    ]
    plan = default_test_plan("generation_001", spec_hash(spec))
    plan = plan.model_copy(
        update={
            "tests": [case for case in plan.tests if case.category not in {"syntax", "unit"}]
        }
    )
    generation = DesignerGeneration(test_plan=plan, files=incomplete)
    llm = MockDesignerLLM(generation=generation)
    result = DesignerAgent(
        llm=llm,
        runs_dir=str(tmp_path),
        run_id="case-h2",
    ).design(spec, generated_programmer(spec), "def generate_load_profile(spec):\n    return None\n")
    assert result.status == "design_failed"
    assert llm.calls == 3
    assert any("test_syntax.py" in w for w in result.warnings)
    assert any("test_unit.py" in w for w in result.warnings)
    assert any("missing required test category: syntax" in w for w in result.warnings)
    assert any("missing required test category: unit" in w for w in result.warnings)


def test_h3_retry_with_feedback_then_succeeds(tmp_path: Path) -> None:
    from agents.designer.providers.mock import default_files

    spec = ready_spec()
    digest = spec_hash(spec)
    incomplete_plan = default_test_plan("generation_001", digest).model_copy(
        update={
            "tests": [
                case
                for case in default_test_plan("generation_001", digest).tests
                if case.category != "bounds"
            ]
        }
    )
    bad = DesignerGeneration(test_plan=incomplete_plan, files=default_files())
    good = DesignerGeneration(
        test_plan=default_test_plan("generation_001", digest),
        files=default_files(),
    )
    llm = MockDesignerLLM(canned=[bad, good])
    agent = DesignerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-h3")
    result = agent.design(
        spec,
        generated_programmer(spec),
        "def generate_load_profile(spec):\n    return None\n",
    )
    assert result.status == "designed"
    assert result.design_id == "design_002"
    assert llm.calls == 2
    assert "PREVIOUS DESIGN FAILURES" in llm.prompts[1]
    assert any("bounds" in err for err in llm.prompts[1].splitlines())


def test_h4_remaps_bounds_category_without_retry(tmp_path: Path) -> None:
    from agents.designer.models import TestCase
    from agents.designer.providers.mock import default_files

    spec = ready_spec()
    digest = spec_hash(spec)
    plan = default_test_plan("generation_001", digest)
    tests = [
        case
        if case.category != "bounds"
        else TestCase(
            id="tc-output_contract-bounds",
            name="utilization_bounds",
            category="output_contract",
            purpose="gpu_utilization values are within [0, 1]",
            expected_behavior="0 <= gpu_utilization <= 1",
            source_requirement="gpu_idle_w",
        )
        for case in plan.tests
    ]
    generation = DesignerGeneration(
        test_plan=plan.model_copy(update={"tests": tests}),
        files=default_files(),
    )
    llm = MockDesignerLLM(generation=generation)
    result = DesignerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-h4").design(
        spec,
        generated_programmer(spec),
        "def generate_load_profile(spec):\n    return None\n",
    )
    assert result.status == "designed"
    assert llm.calls == 1
    assert "bounds" in {case.category for case in result.test_plan.tests}


def test_i_provider_independence(tmp_path: Path) -> None:
    spec = ready_spec()
    result = DesignerAgent(
        llm=MockDesignerLLM(),
        runs_dir=str(tmp_path),
        run_id="case-i",
        provider="mock",
        model_name="configurable-model-name",
    ).design(spec, generated_programmer(spec), "def generate_load_profile(spec):\n    return None\n")
    assert result.status == "designed"
    assert result.model_name == "configurable-model-name"


def test_j_artifacts_isolated(tmp_path: Path) -> None:
    spec = ready_spec()
    result = DesignerAgent(
        llm=MockDesignerLLM(),
        runs_dir=str(tmp_path),
        run_id="case-j",
    ).design(spec, generated_programmer(spec), "def generate_load_profile(spec):\n    return None\n")
    root = (tmp_path / "case-j" / "designer" / "design_001").resolve()
    for path in result.generated_test_files:
        assert Path(path).resolve().is_relative_to(root)


def test_k_provenance(tmp_path: Path) -> None:
    spec = ready_spec()
    result = DesignerAgent(
        llm=MockDesignerLLM(),
        runs_dir=str(tmp_path),
        run_id="case-k",
        provider="mock",
        model_name="configurable-model-name",
    ).design(spec, generated_programmer(spec), "def generate_load_profile(spec):\n    return None\n")
    assert result.spec_hash == spec_hash(spec)
    assert result.baseline_generation_id == "generation_001"
    assert result.design_id == "design_001"
    assert result.prompt_version == "designer_v4"
    assert result.model_provider == "mock"
    assert result.model_name == "configurable-model-name"


def test_h5_rejects_dict_based_spec_fixture(tmp_path: Path) -> None:
    from agents.designer.providers.mock import default_files, default_test_plan

    spec = ready_spec()
    digest = spec_hash(spec)
    bad_conftest = GeneratedTestFile(
        relative_path="tests/conftest.py",
        content=(
            "import json\n"
            "from pathlib import Path\n"
            "import pytest\n"
            "SPEC_PATH = Path(__file__).resolve().parents[1] / 'spec.json'\n"
            "@pytest.fixture\n"
            "def spec():\n"
            "    return json.loads(SPEC_PATH.read_text(encoding='utf-8'))\n"
            "@pytest.fixture\n"
            "def generate_load_profile():\n"
            "    def _fn(s):\n"
            "        return None\n"
            "    return _fn\n"
        ),
    )
    files = [bad_conftest] + [
        f for f in default_files() if f.relative_path != "tests/conftest.py"
    ]
    # Point unit test at dict fixture like the failing LLM suite.
    files = [
        (
            GeneratedTestFile(
                relative_path=f.relative_path,
                content=f.content.replace(
                    "generate_load_profile(data_center_spec)",
                    "generate_load_profile(spec)",
                ).replace("data_center_spec,", "spec,"),
            )
            if f.relative_path.startswith("tests/test_")
            else f
        )
        for f in files
    ]
    generation = DesignerGeneration(
        test_plan=default_test_plan("generation_001", digest),
        files=files,
    )
    llm = MockDesignerLLM(generation=generation)
    result = DesignerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-h5").design(
        spec,
        generated_programmer(spec),
        "def generate_load_profile(spec):\n    return None\n",
    )
    assert result.status == "design_failed"
    assert llm.calls == 3
    assert any("DataCenterSpec" in w or "data_center_spec" in w for w in result.warnings)
