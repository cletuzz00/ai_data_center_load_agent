"""Shared builders for Summarizer / Finalizer tests. Offline only."""

from __future__ import annotations

from pathlib import Path

from engine.optimization.models import BASELINE_CANDIDATE_ID, CandidateEvaluation, OptimizationResult
from agents.pcoder.hashing import sha256_text
from agents.programmer.fingerprint import spec_hash
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.selection.models import (
    CandidateComparisonRecord,
    CandidateEligibility,
    SelectionPolicy,
    SelectionResult,
)
from engine.selection.policy import policy_hash
from tests.selection_agent.helpers import (
    make_evaluation,
    make_optimization_result,
    make_spec,
)


def write_candidate_source(
    runs_dir: Path,
    run_id: str,
    candidate_id: str,
    source: str,
    *,
    baseline_generation_id: str = "generation_001",
) -> Path:
    if candidate_id == BASELINE_CANDIDATE_ID:
        path = runs_dir / run_id / "programmer" / baseline_generation_id / "baseline.py"
    else:
        path = runs_dir / run_id / "candidates" / candidate_id / "candidate.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def write_load_profile(
    path: Path,
    content: str | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is None:
        content = (
            "time_seconds,total_power_mw,it_power_mw,cooling_power_mw,auxiliary_power_mw\n"
            "0,90,75,12.75,2.25\n"
            "60,90,75,12.75,2.25\n"
        )
    path.write_text(content, encoding="utf-8")
    return path


def materialize_evaluation(
    runs_dir: Path,
    spec: DataCenterSpec,
    *,
    candidate_id: str,
    iteration: int,
    source: str | None = None,
    run_id: str = "sum-run",
    electrical_passed: bool = True,
    score: float = 100.0,
    peak_facility_power_mw: float | None = 90.0,
    warnings: list | None = None,
    violations: list | None = None,
) -> CandidateEvaluation:
    body = source or f"# candidate {candidate_id}\nprint({iteration})\n"
    candidate_path = write_candidate_source(runs_dir, run_id, candidate_id, body)
    profile = write_load_profile(
        runs_dir / run_id / "profiles" / f"{candidate_id}_load_profile.csv"
    )
    digest = sha256_text(body)
    return make_evaluation(
        spec,
        candidate_id=candidate_id,
        iteration=iteration,
        run_id=run_id,
        electrical_passed=electrical_passed,
        score=score,
        peak_facility_power_mw=peak_facility_power_mw,
        peak_capacity_utilization_percent=(
            None
            if peak_facility_power_mw is None
            else (peak_facility_power_mw / float(spec.site_capacity_mw or 100.0)) * 100.0
        ),
        warnings=warnings or [],
        violations=violations or [],
        load_profile_path=str(profile),
        candidate_hash=digest,
        execution_id=f"execution_{candidate_id}",
        validation_id=f"validation_{candidate_id}",
    )


def make_selection_result(
    spec: DataCenterSpec,
    optimization_result: OptimizationResult,
    *,
    status: str = "selected",
    selected_candidate_id: str | None = None,
    selected_evaluation: CandidateEvaluation | None = None,
    selection_reason: str = "highest electrical score among eligible candidates",
    selected_candidate_path: str | None = None,
    error_reason: str | None = None,
) -> SelectionResult:
    policy = SelectionPolicy()
    evaluations = list(optimization_result.evaluations)
    selected = selected_evaluation
    if selected is None and selected_candidate_id is not None:
        selected = next(
            (e for e in evaluations if e.candidate_id == selected_candidate_id),
            None,
        )
    eligibility = []
    comparison = []
    for evaluation in evaluations:
        eligible = evaluation.hard_gate_passed
        eligibility.append(
            CandidateEligibility(
                candidate_id=evaluation.candidate_id,
                eligible=eligible,
                execution_passed=evaluation.execution_result is not None
                and evaluation.execution_result.status == "success",
                tests_passed=evaluation.execution_result is not None
                and evaluation.execution_result.tests_failed == 0,
                electrical_validation_passed=bool(
                    evaluation.electrical_validation
                    and evaluation.electrical_validation.passed
                ),
                blocking_violation_count=(
                    0
                    if evaluation.electrical_validation is None
                    else len(evaluation.electrical_validation.blocking_violations)
                ),
                required_artifacts_present=True,
                exclusion_reasons=[] if eligible else ["ELECTRICAL_VALIDATION_FAILED"],
            )
        )
        metrics = (
            None
            if evaluation.electrical_validation is None
            else evaluation.electrical_validation.metrics
        )
        comparison.append(
            CandidateComparisonRecord(
                candidate_id=evaluation.candidate_id,
                eligible=eligible,
                electrical_score=(
                    None
                    if evaluation.electrical_validation is None
                    else evaluation.electrical_validation.score
                ),
                blocking_violation_count=(
                    0
                    if evaluation.electrical_validation is None
                    else len(evaluation.electrical_validation.blocking_violations)
                ),
                warning_count=(
                    0
                    if evaluation.electrical_validation is None
                    else len(evaluation.electrical_validation.warnings)
                ),
                peak_facility_power_mw=(
                    None if metrics is None else metrics.peak_facility_power_mw
                ),
                capacity_utilization_percent=(
                    None if metrics is None else metrics.peak_capacity_utilization_percent
                ),
                capacity_headroom_mw=(
                    None if metrics is None else metrics.capacity_headroom_mw
                ),
                peak_ramp_mw_per_min=(
                    None if metrics is None else metrics.peak_ramp_mw_per_min
                ),
                total_energy_mwh=None if metrics is None else metrics.total_energy_mwh,
                runtime_seconds=evaluation.objective.execution_runtime_seconds,
                judge_verdict=evaluation.objective.judge_verdict,
                candidate_hash=evaluation.candidate_hash,
                iteration=evaluation.iteration,
                evaluation_id=evaluation.evaluation_id,
            )
        )

    return SelectionResult(
        run_id=optimization_result.run_id,
        selection_id="selection_001",
        optimization_id=optimization_result.optimization_id,
        status=status,  # type: ignore[arg-type]
        spec_hash=spec_hash(spec),
        selected_candidate_id=None if selected is None else selected.candidate_id,
        selected_candidate_hash=None if selected is None else selected.candidate_hash,
        selected_evaluation_id=None if selected is None else selected.evaluation_id,
        selected_candidate_path=selected_candidate_path,
        best_diagnostic_candidate_id=(
            None
            if not evaluations
            else max(
                evaluations,
                key=lambda e: (
                    e.electrical_validation.score
                    if e.electrical_validation is not None
                    else -1.0
                ),
            ).candidate_id
        ),
        eligibility_results=eligibility,
        comparison_records=comparison,
        selection_reason=selection_reason,
        policy_hash=policy_hash(policy),
        policy=policy,
        error_reason=error_reason,
        created_at=utc_now(),
    )


__all__ = [
    "make_spec",
    "make_optimization_result",
    "make_selection_result",
    "materialize_evaluation",
    "write_candidate_source",
    "write_load_profile",
]
