"""Deterministic hard gates for the optimization loop.

Thin wrapper over judge.hard_gates. JudgeAgent never decides whether a candidate
passes; only Executor + ElectricalValidator results do.
"""

from __future__ import annotations

from agents.analyzer.models import AnalysisResult
from engine.executor.models import ExecutionResult
from agents.judge.hard_gates import build_hard_gate_summary, is_hard_failure
from agents.judge.models import JudgeAssessment
from engine.measured.models import MeasuredValidationResult
from engine.optimization.models import EvaluationStatus, ObjectiveSnapshot
from engine.validation.models import ElectricalValidationResult


def hard_gate_passed(
    execution: ExecutionResult | None,
    electrical: ElectricalValidationResult | None,
    measured: MeasuredValidationResult | None = None,
) -> bool:
    """True when exec/tests/electrical pass, and measured realism if blocking."""
    if execution is None or electrical is None:
        return False
    if is_hard_failure(build_hard_gate_summary(execution, electrical)):
        return False
    if measured is not None and measured.blocking and not measured.passed:
        return False
    return True


def evaluation_status(
    execution: ExecutionResult | None,
    electrical: ElectricalValidationResult | None,
    judge: JudgeAssessment | None,
    analysis: AnalysisResult | None,
    *,
    judge_requested: bool,
) -> EvaluationStatus:
    """Derive status from component statuses. Never LLM-authored."""
    if execution is None:
        return "incomplete"
    if execution.status not in {"success", "tests_failed"}:
        return "execution_failed"
    if execution.load_profile_path is None:
        return "execution_failed"
    if electrical is None:
        return "validation_failed"
    if electrical.status == "validation_error":
        return "validation_failed"
    if judge_requested and (judge is None or judge.status == "judge_error"):
        return "judge_failed"
    if analysis is None:
        return "incomplete"
    if analysis.status != "completed":
        return "analysis_failed"
    return "completed"


def build_objective_snapshot(
    execution: ExecutionResult | None,
    electrical: ElectricalValidationResult | None,
    judge: JudgeAssessment | None,
    analysis: AnalysisResult | None,
    *,
    evaluation_runtime_seconds: float | None = None,
    objective_evaluation=None,
) -> ObjectiveSnapshot:
    """Collect objective comparison data. No combined ranking score."""
    snapshot = ObjectiveSnapshot(evaluation_runtime_seconds=evaluation_runtime_seconds)
    if execution is not None:
        snapshot.execution_status = execution.status
        snapshot.tests_passed = execution.tests_passed
        snapshot.tests_failed = execution.tests_failed
        snapshot.execution_runtime_seconds = execution.runtime_seconds
    if electrical is not None:
        snapshot.electrical_validation_passed = bool(electrical.passed)
        snapshot.electrical_score = electrical.score
        snapshot.blocking_violation_count = len(electrical.blocking_violations)
        snapshot.warning_count = len(electrical.warnings)
        snapshot.blocking_violation_codes = [v.code for v in electrical.blocking_violations]
        metrics = electrical.metrics
        peak_total = metrics.peak_total_power_mw or metrics.peak_facility_power_mw
        snapshot.peak_total_power_mw = peak_total
        snapshot.peak_facility_power_mw = peak_total
        snapshot.site_capacity_mw = metrics.site_capacity_mw
        snapshot.peak_ramp_mw_per_min = metrics.peak_ramp_mw_per_min
        snapshot.facility_energy_mwh = (
            metrics.facility_energy_mwh or metrics.total_energy_mwh
        )
        if peak_total is not None and metrics.site_capacity_mw is not None:
            exceedance = peak_total - metrics.site_capacity_mw
            snapshot.capacity_exceedance_mw = max(exceedance, 0.0)
    if objective_evaluation is not None:
        snapshot.target_total_power_mw = objective_evaluation.target_total_power_mw
        snapshot.target_error_mw = objective_evaluation.target_error_mw
        snapshot.target_error_percent = objective_evaluation.target_error_percent
        snapshot.objective_score = objective_evaluation.objective_score
    if judge is not None:
        snapshot.judge_verdict = judge.verdict
        snapshot.judge_status = judge.status
        snapshot.judge_issue_count = len(judge.issues)
    if analysis is not None:
        snapshot.analyzer_next_action = analysis.recommended_next_action
        snapshot.analyzer_candidate_state = analysis.candidate_state
    return snapshot
