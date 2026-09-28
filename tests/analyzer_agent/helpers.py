"""Helpers for AnalyzerAgent tests."""

from __future__ import annotations

from agents.judge.hard_gates import build_hard_gate_summary
from agents.judge.models import (
    ElectricalInterpretation,
    JudgeAssessment,
    JudgeIssue,
    RequirementCoverageAssessment,
)
from agents.programmer.fingerprint import spec_hash
from agents.requirements.storage import utc_now
from tests.judge_agent.helpers import (
    BASELINE_SOURCE,
    capacity_violation,
    make_designer,
    make_electrical,
    make_execution,
    make_programmer,
    make_spec,
    write_baseline_artifact,
)
from engine.validation.models import ElectricalValidationResult, ValidationViolation

__all__ = [
    "BASELINE_SOURCE",
    "capacity_violation",
    "make_designer",
    "make_electrical",
    "make_execution",
    "make_judge",
    "make_programmer",
    "make_spec",
    "write_baseline_artifact",
]


def make_judge(
    spec: DataCenterSpec,
    execution: ExecutionResult,
    electrical: ElectricalValidationResult,
    *,
    verdict: str = "acceptable",
    status: str = "completed",
    issues: list[JudgeIssue] | None = None,
) -> JudgeAssessment:
    gates = build_hard_gate_summary(execution, electrical)
    return JudgeAssessment(
        run_id=execution.run_id,
        judge_id="judge_001",
        status=status,  # type: ignore[arg-type]
        spec_hash=spec_hash(spec),
        baseline_generation_id=execution.baseline_generation_id,
        design_id=execution.design_id,
        execution_id=execution.execution_id,
        validation_id=electrical.validation_id,
        verdict=verdict,  # type: ignore[arg-type]
        hard_gate_summary=gates,
        requirement_coverage=RequirementCoverageAssessment(),
        electrical_interpretation=ElectricalInterpretation(
            deterministic_validation_passed=bool(electrical.passed),
            important_violations=[v.code for v in electrical.blocking_violations],
        ),
        issues=list(issues or []),
        confidence=0.8,
        model_provider="mock",
        model_name="mock-judge",
        created_at=utc_now(),
    )


def facility_mismatch() -> ValidationViolation:
    return ValidationViolation(
        code="FACILITY_POWER_MISMATCH",
        category="facility",
        severity="error",
        message="facility_power_mw does not match it * pue",
        blocking=True,
    )
