"""Programmer Agent tests A-J. No network. No execution of baseline.py."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from agents.programmer.agent import ProgrammerAgent
from agents.programmer.contracts import PROMPT_VERSION
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerGeneration, ProgrammerNotReadyError
from agents.programmer.providers.mock import MockProgrammerLLM
from agents.requirements.schema import (
    DataCenterSpec,
    RequirementsAgentResult,
    RequirementsState,
)
from agents.requirements.storage import utc_now


def ready_spec(**overrides: object) -> DataCenterSpec:
    payload = {
        "site_capacity_mw": 100,
        "number_of_nodes": 10_000,
        "gpus_per_node": 8,
        "gpu_idle_w": 100,
        "gpu_max_w": 700,
        "cpu_power_w": 300,
        "memory_power_w": 150,
        "other_node_power_w": 100,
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


def incomplete_result() -> RequirementsAgentResult:
    now = utc_now()
    return RequirementsAgentResult(
        status="needs_clarification",
        state=RequirementsState(
            run_id="incomplete",
            spec=DataCenterSpec(site_capacity_mw=100),
            created_at=now,
            updated_at=now,
        ),
        questions=["What PUE should be used?"],
        spec=None,
    )


def ready_result(spec: DataCenterSpec | None = None) -> RequirementsAgentResult:
    spec = spec or ready_spec()
    now = utc_now()
    return RequirementsAgentResult(
        status="ready_for_programming",
        state=RequirementsState(
            run_id="ready",
            spec=spec,
            ready_for_programming=True,
            revision_number=7,
            created_at=now,
            updated_at=now,
        ),
        questions=[],
        spec=spec,
    )


def test_a_rejects_incomplete_requirements(tmp_path: Path) -> None:
    llm = MockProgrammerLLM()
    agent = ProgrammerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-a")
    with pytest.raises(ProgrammerNotReadyError):
        agent.generate(requirements_result=incomplete_result())
    assert llm.calls == 0
    assert not (tmp_path / "case-a" / "programmer" / "baseline.py").exists()


def test_b_accepts_ready_specification(tmp_path: Path) -> None:
    llm = MockProgrammerLLM()
    agent = ProgrammerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-b")
    result = agent.generate(requirements_result=ready_result())
    assert llm.calls == 1
    assert result.status == "generated"
    artifact = tmp_path / "case-b" / "programmer" / "generation_001" / "baseline.py"
    assert artifact.is_file()
    ast.parse(artifact.read_text(encoding="utf-8"))


def test_d_structured_output(tmp_path: Path) -> None:
    llm = MockProgrammerLLM()
    agent = ProgrammerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-d")
    result = agent.generate(spec=ready_spec())
    assert result.source_code
    assert result.dependencies
    assert result.entrypoint == "generate_load_profile"
    assert "spec_hash" in result.generation_metadata
    assert result.generation_metadata["prompt_version"] == PROMPT_VERSION
    assert result.assumptions_used


def test_e_invalid_syntax_not_promoted(tmp_path: Path) -> None:
    llm = MockProgrammerLLM(
        ProgrammerGeneration(source_code="def generate_load_profile(", entrypoint="generate_load_profile")
    )
    agent = ProgrammerAgent(llm=llm, runs_dir=str(tmp_path), run_id="case-e")
    result = agent.generate(spec=ready_spec())
    assert result.status == "generation_failed"
    root = tmp_path / "case-e" / "programmer"
    assert (root / "generation_001" / "baseline.py").is_file()
    assert not (root / "baseline.py").exists()
    assert not (root / "latest.json").exists()


def test_h_trusted_core_not_overwritten(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[2]
    watched = [
        repo / "engine" / "electrical" / "gpu.py",
        repo / "agents" / "requirements" / "schema.py",
        repo / "engine" / "validation" / "validator.py",
    ]
    before = {path: path.read_bytes() for path in watched}
    agent = ProgrammerAgent(
        llm=MockProgrammerLLM(),
        runs_dir=str(tmp_path),
        run_id="case-h",
    )
    agent.generate(spec=ready_spec())
    for path, content in before.items():
        assert path.read_bytes() == content
    written = list((tmp_path / "case-h" / "programmer").rglob("*"))
    assert written
    assert all("electrical" not in path.parts or path.parts[0] != "electrical" for path in written)


def test_i_provider_independence(tmp_path: Path) -> None:
    agent = ProgrammerAgent(
        llm=MockProgrammerLLM(),
        runs_dir=str(tmp_path),
        run_id="case-i",
        provider="mock",
        model_name="configurable-model-name",
    )
    result = agent.generate(spec=ready_spec())
    assert result.status == "generated"
    assert result.model_name == "configurable-model-name"


def test_j_regeneration_preserves_generations(tmp_path: Path) -> None:
    spec = ready_spec()
    agent = ProgrammerAgent(
        llm=MockProgrammerLLM(),
        runs_dir=str(tmp_path),
        run_id="case-j",
    )
    first = agent.generate(spec=spec)
    second = agent.generate(spec=spec, regenerate=True)
    assert first.generation_id != second.generation_id
    assert first.generation_metadata["spec_hash"] == second.generation_metadata["spec_hash"]
    assert first.generation_metadata["spec_hash"] == spec_hash(spec)
    root = tmp_path / "case-j" / "programmer"
    assert (root / "generation_001").is_dir()
    assert (root / "generation_002").is_dir()
    assert (root / "latest.json").is_file()


def test_incomplete_spec_without_result_is_rejected(tmp_path: Path) -> None:
    llm = MockProgrammerLLM()
    agent = ProgrammerAgent(llm=llm, runs_dir=str(tmp_path), run_id="partial")
    with pytest.raises(ProgrammerNotReadyError):
        agent.generate(spec=DataCenterSpec(site_capacity_mw=100))
    assert llm.calls == 0
