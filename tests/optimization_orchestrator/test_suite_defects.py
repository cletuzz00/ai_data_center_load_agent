"""Suite-defect detection from repeated identical test failures."""

from __future__ import annotations

from engine.executor.models import ExecutionResult, TestFailure
from engine.optimization.models import CandidateEvaluation
from engine.optimization.suite_defects import detect_suite_defects
from engine.validation.models import ElectricalMetrics, ElectricalValidationResult
from agents.requirements.storage import utc_now
from tests.optimization_orchestrator.helpers import config


def _eval(
    candidate_id: str,
    *,
    test_id: str,
    origin: str,
    electrical_passed: bool = True,
) -> CandidateEvaluation:
    execution = ExecutionResult(
        run_id="r",
        execution_id=f"ex_{candidate_id}",
        status="tests_failed",
        baseline_generation_id="g",
        design_id="d",
        spec_hash="s" * 64,
        timeout_seconds=30.0,
        load_profile_path="/tmp/profile.csv",
        test_failures=[
            TestFailure(
                test_id=test_id,
                kind="error",
                error_type="FileNotFoundError",
                message="bad path",
                origin=origin,  # type: ignore[arg-type]
            )
        ],
        created_at=utc_now(),
    )
    electrical = ElectricalValidationResult(
        run_id="r",
        validation_id=f"v_{candidate_id}",
        execution_id=execution.execution_id,
        status="passed" if electrical_passed else "failed",
        spec_hash="s" * 64,
        passed=electrical_passed,
        metrics=ElectricalMetrics(),
        score=100.0 if electrical_passed else 0.0,
        checks_total=10,
        checks_passed=10 if electrical_passed else 0,
        checks_failed=0 if electrical_passed else 10,
        validator_version="test",
        created_at=utc_now(),
    )
    return CandidateEvaluation(
        candidate_id=candidate_id,
        candidate_hash=candidate_id.ljust(64, "0"),
        iteration=1,
        evaluation_id=f"ev_{candidate_id}",
        execution_result=execution,
        electrical_validation=electrical,
        hard_gate_passed=False,
        evaluation_status="completed",
        created_at=utc_now(),
    )


def test_detects_harness_failure_shared_by_all() -> None:
    evaluations = [
        _eval("candidate_001", test_id="tests/test_syntax.py::test_x", origin="test_harness"),
        _eval("candidate_002", test_id="tests/test_syntax.py::test_x", origin="test_harness"),
    ]
    defects = detect_suite_defects(evaluations, config(suite_defect_min_candidates=2))
    assert len(defects) == 1
    assert defects[0].test_id.endswith("test_x")


def test_ignores_candidate_origin() -> None:
    evaluations = [
        _eval("candidate_001", test_id="t", origin="candidate"),
        _eval("candidate_002", test_id="t", origin="candidate"),
    ]
    assert detect_suite_defects(evaluations, config()) == []
