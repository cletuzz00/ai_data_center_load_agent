"""Deterministic candidate_state and recommended_next_action seeds."""

from __future__ import annotations

from agents.analyzer.models import CandidateState, RecommendedNextAction
from engine.executor.models import ExecutionResult
from agents.judge.models import JudgeAssessment
from engine.validation.models import ElectricalValidationResult

_EXEC_FAIL = frozenset({"program_failed", "timeout", "executor_error"})


def compute_candidate_state(
    execution: ExecutionResult,
    electrical: ElectricalValidationResult,
    judge: JudgeAssessment | None,
) -> CandidateState:
    if execution.status in _EXEC_FAIL or execution.load_profile_path is None:
        return "execution_failure"
    if execution.status == "tests_failed":
        return "test_failure"
    if not electrical.passed:
        return "electrical_failure"
    if judge is not None:
        if judge.verdict in {"acceptable_with_concerns", "needs_improvement"}:
            return "valid_with_improvements"
        if any(i.severity in {"high", "critical"} for i in judge.issues):
            return "valid_with_improvements"
    return "valid"


def seed_recommended_next_action(state: CandidateState) -> RecommendedNextAction:
    if state in {"execution_failure", "test_failure", "electrical_failure"}:
        return "repair_candidate"
    if state == "valid_with_improvements":
        return "improve_candidate"
    return "no_change_needed"
