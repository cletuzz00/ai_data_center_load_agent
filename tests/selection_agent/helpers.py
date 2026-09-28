"""Builders for CandidateSelector tests. Offline only. No LLM."""

from __future__ import annotations

from engine.optimization.hard_gates import hard_gate_passed
from engine.optimization.models import (
    BASELINE_CANDIDATE_ID,
    CandidateEvaluation,
    ObjectiveSnapshot,
    OptimizationConfig,
    OptimizationResult,
)
from agents.pcoder.hashing import sha256_text
from agents.programmer.fingerprint import spec_hash
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.selection.models import SelectionPolicy
from engine.validation.models import (
    ElectricalMetrics,
    ElectricalValidationResult,
    ValidationViolation,
)
from engine.executor.models import ExecutionResult

RUN_ID = "sel-run"


def make_spec(**overrides: object) -> DataCenterSpec:
    payload: dict[str, object] = {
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
        "duration_hours": 1,
        "timestep_seconds": 60,
        "random_seed": 42,
    }
    payload.update(overrides)
    return DataCenterSpec.model_validate(payload)


def policy(**overrides: object) -> SelectionPolicy:
    return SelectionPolicy.model_validate(overrides) if overrides else SelectionPolicy()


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


def warning_violation() -> ValidationViolation:
    return ValidationViolation(
        code="MINOR_RAMP_WARNING",
        category="ramp_rate",
        severity="warning",
        message="ramp near limit",
        blocking=False,
    )


def make_execution(
    spec: DataCenterSpec,
    *,
    run_id: str = RUN_ID,
    execution_id: str = "execution_001",
    status: str = "success",
    load_profile_path: str | None = "/tmp/load_profile.csv",
    runtime_seconds: float | None = 1.0,
    spec_hash_override: str | None = None,
) -> ExecutionResult:
    return ExecutionResult(
        run_id=run_id,
        execution_id=execution_id,
        status=status,  # type: ignore[arg-type]
        baseline_generation_id="generation_001",
        design_id="design_001",
        spec_hash=spec_hash_override or spec_hash(spec),
        tests_passed=8 if status == "success" else 0,
        tests_failed=0 if status == "success" else 1,
        load_profile_path=load_profile_path,
        runtime_seconds=runtime_seconds,
        timeout_seconds=60.0,
        created_at=utc_now(),
    )


def make_electrical(
    spec: DataCenterSpec,
    *,
    run_id: str = RUN_ID,
    execution_id: str = "execution_001",
    validation_id: str = "validation_001",
    passed: bool = True,
    score: float = 100.0,
    violations: list[ValidationViolation] | None = None,
    warnings: list[ValidationViolation] | None = None,
    peak_facility_power_mw: float | None = None,
    peak_capacity_utilization_percent: float | None = None,
    peak_ramp_mw_per_min: float = 2.0,
    facility_energy_mwh: float = 40.0,
    capacity_headroom_mw: float | None = None,
    spec_hash_override: str | None = None,
) -> ElectricalValidationResult:
    blocking = list(violations or [])
    peak = peak_facility_power_mw
    if peak is None:
        peak = 90.0 if passed else 120.0
    util = peak_capacity_utilization_percent
    if util is None:
        util = (peak / float(spec.site_capacity_mw or 100.0)) * 100.0
    headroom = capacity_headroom_mw
    if headroom is None:
        headroom = float(spec.site_capacity_mw or 100.0) - peak
    return ElectricalValidationResult(
        run_id=run_id,
        validation_id=validation_id,
        execution_id=execution_id,
        status="passed" if passed else "failed",
        spec_hash=spec_hash_override or spec_hash(spec),
        passed=passed,
        blocking_violations=blocking,
        warnings=list(warnings or []),
        metrics=ElectricalMetrics(
            site_capacity_mw=float(spec.site_capacity_mw or 0),
            peak_facility_power_mw=peak,
            peak_total_power_mw=peak,
            peak_capacity_utilization_percent=util,
            capacity_headroom_mw=headroom,
            peak_ramp_mw_per_min=peak_ramp_mw_per_min,
            facility_energy_mwh=facility_energy_mwh,
            total_energy_mwh=facility_energy_mwh,
            peak_it_power_mw=peak * 0.833 if peak else None,
            peak_cooling_power_mw=peak * 0.14167 if peak else None,
            peak_auxiliary_power_mw=peak * 0.025 if peak else None,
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


def make_evaluation(
    spec: DataCenterSpec,
    *,
    candidate_id: str,
    iteration: int,
    run_id: str = RUN_ID,
    execution_status: str = "success",
    load_profile_path: str | None = "/tmp/load_profile.csv",
    electrical_passed: bool = True,
    score: float = 100.0,
    violations: list[ValidationViolation] | None = None,
    warnings: list[ValidationViolation] | None = None,
    peak_facility_power_mw: float | None = None,
    peak_capacity_utilization_percent: float | None = None,
    peak_ramp_mw_per_min: float = 2.0,
    facility_energy_mwh: float = 40.0,
    runtime_seconds: float | None = 1.0,
    judge_verdict: str | None = "acceptable",
    candidate_hash: str | None = None,
    execution_id: str | None = None,
    validation_id: str | None = None,
    execution_spec_hash: str | None = None,
    electrical_spec_hash: str | None = None,
    mismatch_execution_ids: bool = False,
    include_execution: bool = True,
    include_electrical: bool = True,
) -> CandidateEvaluation:
    exec_id = execution_id or f"execution_{iteration + 1:03d}"
    val_id = validation_id or f"validation_{iteration + 1:03d}"
    execution = None
    if include_execution:
        execution = make_execution(
            spec,
            run_id=run_id,
            execution_id=exec_id,
            status=execution_status,
            load_profile_path=load_profile_path,
            runtime_seconds=runtime_seconds,
            spec_hash_override=execution_spec_hash,
        )
    electrical = None
    if include_electrical:
        electrical = make_electrical(
            spec,
            run_id=run_id,
            execution_id=exec_id if not mismatch_execution_ids else "execution_OTHER",
            validation_id=val_id,
            passed=electrical_passed,
            score=score,
            violations=violations,
            warnings=warnings,
            peak_facility_power_mw=peak_facility_power_mw,
            peak_capacity_utilization_percent=peak_capacity_utilization_percent,
            peak_ramp_mw_per_min=peak_ramp_mw_per_min,
            facility_energy_mwh=facility_energy_mwh,
            spec_hash_override=electrical_spec_hash,
        )
    digest = candidate_hash or sha256_text(f"source::{candidate_id}::{iteration}")
    gate = hard_gate_passed(execution, electrical)
    objective = ObjectiveSnapshot(
        execution_status=None if execution is None else execution.status,
        tests_passed=None if execution is None else execution.tests_passed,
        tests_failed=None if execution is None else execution.tests_failed,
        electrical_validation_passed=bool(electrical.passed) if electrical else False,
        electrical_score=None if electrical is None else electrical.score,
        blocking_violation_count=(
            0 if electrical is None else len(electrical.blocking_violations)
        ),
        warning_count=0 if electrical is None else len(electrical.warnings),
        blocking_violation_codes=(
            [] if electrical is None else [v.code for v in electrical.blocking_violations]
        ),
        peak_facility_power_mw=(
            None if electrical is None else electrical.metrics.peak_facility_power_mw
        ),
        site_capacity_mw=(
            None if electrical is None else electrical.metrics.site_capacity_mw
        ),
        peak_ramp_mw_per_min=(
            None if electrical is None else electrical.metrics.peak_ramp_mw_per_min
        ),
        facility_energy_mwh=(
            None if electrical is None else electrical.metrics.facility_energy_mwh
        ),
        judge_verdict=judge_verdict,
        judge_status="completed" if judge_verdict else None,
        execution_runtime_seconds=runtime_seconds,
    )
    return CandidateEvaluation(
        candidate_id=candidate_id,
        candidate_hash=digest,
        iteration=iteration,
        evaluation_id=f"evaluation_{iteration + 1:03d}",
        execution_result=execution,
        electrical_validation=electrical,
        hard_gate_passed=gate,
        evaluation_status="completed",
        objective=objective,
        created_at=utc_now(),
    )


def make_optimization_result(
    spec: DataCenterSpec,
    evaluations: list[CandidateEvaluation],
    *,
    run_id: str = RUN_ID,
    optimization_id: str = "optimization_001",
) -> OptimizationResult:
    hashes = {e.candidate_id: e.candidate_hash for e in evaluations}
    return OptimizationResult(
        run_id=run_id,
        optimization_id=optimization_id,
        status="completed",
        strategy="iterative",
        spec_hash=spec_hash(spec),
        baseline_candidate_id=BASELINE_CANDIDATE_ID,
        baseline_generation_id="generation_001",
        design_id="design_001",
        config=OptimizationConfig(),
        evaluations=evaluations,
        generated_candidate_ids=[
            e.candidate_id
            for e in evaluations
            if e.candidate_id != BASELINE_CANDIDATE_ID
        ],
        iterations_completed=max((e.iteration for e in evaluations), default=0),
        stop_reason="MAX_ITERATIONS",
        valid_candidate_ids=[e.candidate_id for e in evaluations if e.hard_gate_passed],
        failed_candidate_ids=[
            e.candidate_id for e in evaluations if not e.hard_gate_passed
        ],
        candidate_hashes=hashes,
        started_at=utc_now(),
        completed_at=utc_now(),
    )


def valid_eval(
    spec: DataCenterSpec,
    candidate_id: str,
    iteration: int,
    *,
    score: float = 100.0,
    warnings: int = 0,
    utilization: float = 90.0,
    ramp: float = 2.0,
    energy: float = 40.0,
    runtime: float = 1.0,
    judge_verdict: str = "acceptable",
) -> CandidateEvaluation:
    warn_list = [warning_violation() for _ in range(warnings)]
    return make_evaluation(
        spec,
        candidate_id=candidate_id,
        iteration=iteration,
        score=score,
        warnings=warn_list,
        peak_facility_power_mw=utilization,  # site=100 → util% ≈ utilization
        peak_capacity_utilization_percent=utilization,
        peak_ramp_mw_per_min=ramp,
        facility_energy_mwh=energy,
        runtime_seconds=runtime,
        judge_verdict=judge_verdict,
    )


def invalid_electrical_eval(
    spec: DataCenterSpec,
    candidate_id: str,
    iteration: int,
    *,
    score: float = 99.0,
) -> CandidateEvaluation:
    return make_evaluation(
        spec,
        candidate_id=candidate_id,
        iteration=iteration,
        electrical_passed=False,
        score=score,
        violations=[capacity_violation()],
        peak_facility_power_mw=120.0,
        peak_capacity_utilization_percent=120.0,
        judge_verdict="acceptable",
    )
