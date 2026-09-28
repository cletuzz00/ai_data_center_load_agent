"""Deterministic hard-gate summary and verdict enforcement.

JudgeAgent is advisory. Hard acceptance constraints come from deterministic systems.
"""

from __future__ import annotations

from engine.executor.models import ExecutionResult
from agents.judge.models import HardGateSummary, JudgeVerdict
from engine.validation.models import ElectricalValidationResult

ALLOWED_SOFT_VERDICTS = frozenset(
    {"acceptable", "acceptable_with_concerns", "needs_improvement"}
)


def build_hard_gate_summary(
    execution: ExecutionResult,
    electrical: ElectricalValidationResult,
) -> HardGateSummary:
    program_ok = (
        execution.status in {"success", "tests_failed"}
        and execution.load_profile_path is not None
    )
    tests_passed = execution.status == "success"
    return HardGateSummary(
        program_executed_successfully=program_ok,
        tests_passed=tests_passed,
        electrical_validation_passed=bool(electrical.passed),
        blocking_violation_count=len(electrical.blocking_violations),
        deterministic_score=electrical.score,
    )


def is_hard_failure(summary: HardGateSummary) -> bool:
    return not (
        summary.program_executed_successfully
        and summary.tests_passed
        and summary.electrical_validation_passed
    )


def finalize_verdict(
    proposed: str | JudgeVerdict,
    *,
    hard_failure: bool,
) -> tuple[JudgeVerdict, list[str]]:
    """Apply trusted hard-gate rules. Returns (verdict, post_process_warnings)."""
    warnings: list[str] = []
    proposed_str = str(proposed).strip()

    if hard_failure:
        if proposed_str in ALLOWED_SOFT_VERDICTS or proposed_str == "acceptable":
            warnings.append(
                f"LLM proposed_verdict={proposed_str!r} overridden by hard failure "
                "→ invalid_due_to_hard_failure"
            )
        return "invalid_due_to_hard_failure", warnings

    if proposed_str == "invalid_due_to_hard_failure":
        warnings.append(
            "LLM proposed invalid_due_to_hard_failure despite passing hard gates; "
            "remapped to needs_improvement"
        )
        return "needs_improvement", warnings

    if proposed_str in ALLOWED_SOFT_VERDICTS:
        return proposed_str, warnings  # type: ignore[return-value]

    warnings.append(
        f"Unrecognized proposed_verdict={proposed_str!r}; defaulting to needs_improvement"
    )
    return "needs_improvement", warnings


def clamp_confidence(value: float) -> tuple[float, list[str]]:
    """Confidence is qualitative assessment confidence in [0, 1], not correctness probability."""
    warnings: list[str] = []
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.5, ["invalid confidence; defaulted to 0.5"]
    if numeric < 0.0 or numeric > 1.0:
        clamped = min(1.0, max(0.0, numeric))
        warnings.append(f"confidence {numeric} clamped to {clamped}")
        return clamped, warnings
    return numeric, warnings
