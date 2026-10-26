"""Measured realism participates in hard gates and eligibility."""

from __future__ import annotations

from pathlib import Path

from agents.programmer.fingerprint import spec_hash
from engine.executor.models import ExecutionResult
from engine.measured.models import MeasuredValidationResult, RealismScore
from engine.optimization.hard_gates import hard_gate_passed
from engine.optimization.models import (
    BASELINE_CANDIDATE_ID,
    CandidateEvaluation,
    OptimizationConfig,
    OptimizationResult,
)
from engine.selection.eligibility import evaluate_eligibility
from engine.selection.models import SelectionPolicy
from engine.validation.models import ElectricalMetrics, ElectricalValidationResult
from tests.optimization_orchestrator.helpers import make_spec


def _exec_and_electrical(tmp_path: Path, spec) -> tuple[ExecutionResult, ElectricalValidationResult]:
    digest = spec_hash(spec)
    profile = tmp_path / "p.csv"
    profile.write_text("time_seconds,total_power_mw\n0,1\n", encoding="utf-8")
    execution = ExecutionResult(
        run_id="r",
        execution_id="e1",
        status="success",
        baseline_generation_id="g1",
        design_id="d1",
        spec_hash=digest,
        program_return_code=0,
        test_return_code=0,
        tests_collected=1,
        tests_passed=1,
        tests_failed=0,
        load_profile_path=str(profile),
        timeout_seconds=60.0,
        warnings=[],
        created_at="2020-01-01T00:00:00Z",
    )
    electrical = ElectricalValidationResult(
        run_id="r",
        execution_id="e1",
        validation_id="v1",
        status="passed",
        passed=True,
        score=100.0,
        spec_hash=digest,
        blocking_violations=[],
        warnings=[],
        failed_check_names=[],
        metrics=ElectricalMetrics(),
        checks_total=1,
        checks_passed=1,
        checks_failed=0,
        validator_version="test",
        created_at="2020-01-01T00:00:00Z",
    )
    return execution, electrical


def test_hard_gate_fails_when_measured_blocking(tmp_path: Path) -> None:
    spec = make_spec()
    execution, electrical = _exec_and_electrical(tmp_path, spec)
    measured_fail = MeasuredValidationResult(
        passed=False,
        blocking=True,
        message="too far",
        realism_score=RealismScore(realism_distance=9.0),
    )
    assert hard_gate_passed(execution, electrical, measured_fail) is False
    measured_pass = measured_fail.model_copy(update={"passed": True})
    assert hard_gate_passed(execution, electrical, measured_pass) is True


def test_eligibility_excludes_measured_mismatch(tmp_path: Path) -> None:
    spec = make_spec()
    execution, electrical = _exec_and_electrical(tmp_path, spec)
    digest = execution.spec_hash
    evaluation = CandidateEvaluation(
        candidate_id=BASELINE_CANDIDATE_ID,
        candidate_hash="abc",
        iteration=0,
        evaluation_id="ev1",
        execution_result=execution,
        electrical_validation=electrical,
        measured_validation=MeasuredValidationResult(
            passed=False, blocking=True, message="mismatch"
        ),
        hard_gate_passed=False,
        evaluation_status="completed",
        created_at="2020-01-01T00:00:00Z",
    )
    opt = OptimizationResult(
        run_id="r",
        optimization_id="o1",
        status="completed",
        strategy="iterative",
        spec_hash=digest,
        baseline_generation_id="g1",
        design_id="d1",
        config=OptimizationConfig(max_iterations=1),
        evaluations=[evaluation],
        stop_reason="MAX_ITERATIONS",
        candidate_hashes={BASELINE_CANDIDATE_ID: "abc"},
        started_at="2020-01-01T00:00:00Z",
        completed_at="2020-01-01T00:00:01Z",
    )
    elig = evaluate_eligibility(evaluation, opt, SelectionPolicy())
    assert elig.eligible is False
    assert "MEASURED_REALISM_MISMATCH" in elig.exclusion_reasons
