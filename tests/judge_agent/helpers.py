"""Helpers for JudgeAgent tests."""

from __future__ import annotations

from pathlib import Path

from agents.designer.models import DesignerResult, TestCase, TestPlan
from engine.executor.models import ExecutionResult
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.validation.models import (
    ElectricalMetrics,
    ElectricalValidationResult,
    ValidationViolation,
)

BASELINE_SOURCE = '''\
"""Minimal baseline for judge tests."""
import pandas as pd
from agents.requirements.schema import DataCenterSpec

def generate_load_profile(spec: DataCenterSpec) -> pd.DataFrame:
    return pd.DataFrame({
        "time_seconds": [0.0],
        "total_power_mw": [1.2],
        "it_power_mw": [1.0],
        "cooling_power_mw": [0.17],
        "auxiliary_power_mw": [0.03],
        "gpu_utilization": [0.5],
        "gpu_power_w": [400.0],
        "server_power_w": [1000.0],
        "apparent_power_mva": [1.263],
        "reactive_power_mvar": [0.4],
    })
'''


def make_spec(**overrides) -> DataCenterSpec:
    data = dict(
        site_capacity_mw=100.0,
        number_of_servers=100,
        gpus_per_server=8,
        gpu_idle_w=100.0,
        gpu_max_w=700.0,
        cpu_power_w=300.0,
        memory_power_w=150.0,
        other_server_power_w=100.0,
        psu_efficiency=0.95,
        pue=1.2,
        power_factor=0.95,
        cooling_fraction_of_overhead=0.85,
        workload_type="training",
        duration_hours=1.0,
        timestep_seconds=60,
        random_seed=42,
    )
    data.update(overrides)
    return DataCenterSpec(**data)


def make_programmer(spec: DataCenterSpec, run_id: str = "run-judge") -> ProgrammerResult:
    digest = spec_hash(spec)
    return ProgrammerResult(
        run_id=run_id,
        generation_id="generation_001",
        status="generated",
        source_code=BASELINE_SOURCE,
        output_file="baseline.py",
        generation_metadata={"spec_hash": digest},
        entrypoint="generate_load_profile",
    )


def make_designer(
    spec: DataCenterSpec,
    *,
    run_id: str = "run-judge",
    weak_tests: bool = False,
) -> DesignerResult:
    digest = spec_hash(spec)
    if weak_tests:
        tests = [
            TestCase(
                id="t1",
                name="test_file_exists",
                category="interface",
                purpose="Check that baseline.py exists",
                expected_behavior="file present",
                blocking=True,
            )
        ]
    else:
        tests = [
            TestCase(
                id="t_eq",
                name="test_facility_power",
                category="equation",
                purpose="Check facility = IT * PUE",
                expected_behavior="allclose",
                blocking=True,
                source_requirement="pue",
            ),
            TestCase(
                id="t_cols",
                name="test_required_columns",
                category="shape",
                purpose="Check required output columns",
                expected_behavior="columns present",
                blocking=True,
            ),
        ]
    plan = TestPlan(
        baseline_generation_id="generation_001",
        spec_hash=digest,
        tests=tests,
    )
    return DesignerResult(
        run_id=run_id,
        design_id="design_001",
        status="designed",
        spec_hash=digest,
        baseline_generation_id="generation_001",
        test_plan=plan,
        generated_test_files=["tests/test_baseline.py"],
        prompt_version="designer_v1",
        created_at=utc_now(),
    )


def make_execution(
    spec: DataCenterSpec,
    *,
    run_id: str = "run-judge",
    status: str = "success",
    load_profile_path: str | None = "/tmp/load_profile.csv",
) -> ExecutionResult:
    return ExecutionResult(
        run_id=run_id,
        execution_id="execution_001",
        status=status,  # type: ignore[arg-type]
        baseline_generation_id="generation_001",
        design_id="design_001",
        spec_hash=spec_hash(spec),
        load_profile_path=load_profile_path,
        tests_passed=1 if status == "success" else 0,
        tests_failed=0 if status == "success" else 1,
        timeout_seconds=60.0,
        created_at=utc_now(),
    )


def make_electrical(
    spec: DataCenterSpec,
    *,
    run_id: str = "run-judge",
    passed: bool = True,
    score: float = 100.0,
    violations: list[ValidationViolation] | None = None,
) -> ElectricalValidationResult:
    blocking = list(violations or [])
    return ElectricalValidationResult(
        run_id=run_id,
        validation_id="validation_001",
        execution_id="execution_001",
        status="passed" if passed else "failed",
        spec_hash=spec_hash(spec),
        passed=passed,
        blocking_violations=blocking,
        warnings=[],
        metrics=ElectricalMetrics(
            site_capacity_mw=float(spec.site_capacity_mw or 0),
            peak_facility_power_mw=50.0 if passed else 120.0,
            peak_capacity_utilization_percent=50.0 if passed else 120.0,
        ),
        score=score,
        checks_total=10,
        checks_passed=10 if passed else 8,
        checks_failed=0 if passed else 2,
        validator_version="electrical_validator_v1",
        created_at=utc_now(),
        baseline_generation_id="generation_001",
        design_id="design_001",
    )


def capacity_violation() -> ValidationViolation:
    return ValidationViolation(
        code="SITE_CAPACITY_EXCEEDED",
        category="capacity",
        severity="critical",
        message="facility power exceeds site capacity",
        blocking=True,
        observed_value=120.0,
        expected_value=100.0,
    )


def write_baseline_artifact(tmp_path: Path, run_id: str, source: str = BASELINE_SOURCE) -> Path:
    path = (
        tmp_path
        / run_id
        / "executions"
        / "execution_001"
        / "workspace"
        / "baseline.py"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    profile = path.parent / "outputs" / "load_profile.csv"
    profile.parent.mkdir(parents=True, exist_ok=True)
    profile.write_text("time_seconds,gpu_utilization\n0,0.5\n", encoding="utf-8")
    return profile
