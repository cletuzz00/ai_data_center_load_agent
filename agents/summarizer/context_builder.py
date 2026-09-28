"""Trusted SummaryContext extraction. No LLM. No CSV parsing."""

from __future__ import annotations

from engine.optimization.models import CandidateEvaluation, OptimizationResult
from agents.programmer.fingerprint import spec_hash
from agents.requirements.schema import DataCenterSpec
from engine.selection.models import SelectionResult
from agents.summarizer.models import SummaryContext, SummaryMetric

_MAX_LIST_ITEMS = 20


def resolve_selected_evaluation(
    optimization_result: OptimizationResult,
    selection_result: SelectionResult,
) -> CandidateEvaluation | None:
    if selection_result.status != "selected":
        return None
    selected_id = selection_result.selected_candidate_id
    evaluation_id = selection_result.selected_evaluation_id
    for evaluation in optimization_result.evaluations:
        if evaluation_id and evaluation.evaluation_id == evaluation_id:
            return evaluation
        if selected_id and evaluation.candidate_id == selected_id:
            return evaluation
    return None


def build_summary_context(
    spec: DataCenterSpec,
    optimization_result: OptimizationResult,
    selection_result: SelectionResult,
    selected_evaluation: CandidateEvaluation | None = None,
) -> SummaryContext:
    evaluation = selected_evaluation or resolve_selected_evaluation(
        optimization_result, selection_result
    )
    execution = None if evaluation is None else evaluation.execution_result
    electrical = None if evaluation is None else evaluation.electrical_validation
    judge = None if evaluation is None else evaluation.judge_assessment
    metrics = None if electrical is None else electrical.metrics

    engineering_status = "unavailable"
    validation_passed: bool | None = None
    if electrical is not None:
        validation_passed = bool(electrical.passed)
        engineering_status = "passed" if electrical.passed else "failed"
    elif selection_result.status == "no_eligible_candidate":
        engineering_status = "failed"

    important_warnings = _bounded(
        []
        if electrical is None
        else [f"{v.code}: {v.message}" for v in electrical.warnings]
    )
    blocking = _bounded(
        []
        if electrical is None
        else [f"{v.code}: {v.message}" for v in electrical.blocking_violations]
    )
    judge_findings = _bounded(_judge_findings(judge))

    utilization = None if metrics is None else metrics.peak_capacity_utilization_percent
    if utilization is None and metrics is not None:
        if (
            metrics.peak_facility_power_mw is not None
            and metrics.site_capacity_mw is not None
            and metrics.site_capacity_mw > 0
        ):
            utilization = (
                100.0 * metrics.peak_facility_power_mw / metrics.site_capacity_mw
            )

    comparison = [
        {
            "candidate_id": record.candidate_id,
            "eligible": record.eligible,
            "electrical_score": record.electrical_score,
            "warning_count": record.warning_count,
            "judge_verdict": record.judge_verdict,
        }
        for record in selection_result.comparison_records[:_MAX_LIST_ITEMS]
    ]

    important_metrics = _build_metrics(
        electrical_score=None if electrical is None else electrical.score,
        peak_facility=None if metrics is None else metrics.peak_facility_power_mw,
        average_facility=None if metrics is None else metrics.average_facility_power_mw,
        site_capacity=None if metrics is None else metrics.site_capacity_mw,
        utilization=utilization,
        headroom=None if metrics is None else metrics.capacity_headroom_mw,
        ramp=None if metrics is None else metrics.peak_ramp_mw_per_min,
        energy=None if metrics is None else (
            metrics.total_energy_mwh or metrics.facility_energy_mwh
        ),
        tests_passed=None if execution is None else execution.tests_passed,
        tests_failed=None if execution is None else execution.tests_failed,
    )

    return SummaryContext(
        run_id=optimization_result.run_id,
        optimization_id=optimization_result.optimization_id,
        selection_id=selection_result.selection_id,
        selection_status=selection_result.status,
        spec_hash=spec_hash(spec),
        specification_summary=_spec_summary(spec),
        optimization_strategy=optimization_result.strategy,
        optimization_stop_reason=optimization_result.stop_reason,
        candidates_generated=len(optimization_result.generated_candidate_ids),
        candidates_evaluated=len(optimization_result.evaluations),
        valid_candidates=list(optimization_result.valid_candidate_ids),
        failed_candidates=list(optimization_result.failed_candidate_ids),
        generated_candidate_ids=list(optimization_result.generated_candidate_ids),
        selected_candidate_id=selection_result.selected_candidate_id,
        selected_candidate_hash=selection_result.selected_candidate_hash,
        selected_evaluation_id=selection_result.selected_evaluation_id,
        selection_reason=selection_result.selection_reason,
        best_diagnostic_candidate_id=selection_result.best_diagnostic_candidate_id,
        deterministic_validation_passed=validation_passed,
        engineering_validation_status=engineering_status,
        electrical_score=None if electrical is None else electrical.score,
        tests_passed=None if execution is None else execution.tests_passed,
        tests_failed=None if execution is None else execution.tests_failed,
        execution_status=None if execution is None else execution.status,
        peak_facility_power_mw=(
            None if metrics is None else metrics.peak_facility_power_mw
        ),
        average_facility_power_mw=(
            None if metrics is None else metrics.average_facility_power_mw
        ),
        site_capacity_mw=None if metrics is None else metrics.site_capacity_mw,
        capacity_utilization_percent=utilization,
        capacity_headroom_mw=None if metrics is None else metrics.capacity_headroom_mw,
        peak_ramp_mw_per_min=None if metrics is None else metrics.peak_ramp_mw_per_min,
        total_energy_mwh=None if metrics is None else metrics.total_energy_mwh,
        facility_energy_mwh=None if metrics is None else metrics.facility_energy_mwh,
        important_warnings=important_warnings,
        blocking_violations=blocking,
        judge_verdict=None if judge is None else judge.verdict,
        judge_findings=judge_findings,
        comparison_snapshot=comparison,
        important_metrics=important_metrics,
        execution_id=None if execution is None else execution.execution_id,
        validation_id=None if electrical is None else electrical.validation_id,
        lineage=dict(optimization_result.lineage),
    )


def _spec_summary(spec: DataCenterSpec) -> dict:
    data = spec.model_dump(mode="json")
    keys = (
        "site_capacity_mw",
        "number_of_servers",
        "gpus_per_server",
        "pue",
        "power_factor",
        "workload_type",
        "duration_hours",
        "timestep_seconds",
        "random_seed",
    )
    return {key: data.get(key) for key in keys}


def _build_metrics(**values: float | int | None) -> list[SummaryMetric]:
    mapping = [
        ("electrical_score", "Electrical score", "ElectricalValidationResult.score"),
        (
            "peak_facility",
            "Peak facility power (MW)",
            "ElectricalValidationResult.metrics.peak_facility_power_mw",
        ),
        (
            "average_facility",
            "Average facility power (MW)",
            "ElectricalValidationResult.metrics.average_facility_power_mw",
        ),
        (
            "site_capacity",
            "Site capacity (MW)",
            "ElectricalValidationResult.metrics.site_capacity_mw",
        ),
        (
            "utilization",
            "Peak capacity utilization (%)",
            "ElectricalValidationResult.metrics.peak_capacity_utilization_percent",
        ),
        (
            "headroom",
            "Capacity headroom (MW)",
            "ElectricalValidationResult.metrics.capacity_headroom_mw",
        ),
        (
            "ramp",
            "Peak ramp (MW/min)",
            "ElectricalValidationResult.metrics.peak_ramp_mw_per_min",
        ),
        (
            "energy",
            "Total energy (MWh)",
            "ElectricalValidationResult.metrics.total_energy_mwh",
        ),
        ("tests_passed", "Tests passed", "ExecutionResult.tests_passed"),
        ("tests_failed", "Tests failed", "ExecutionResult.tests_failed"),
    ]
    metrics: list[SummaryMetric] = []
    for key, name, source in mapping:
        value = values.get(key)
        if value is None:
            continue
        if isinstance(value, float):
            rendered = f"{value:.6g}"
        else:
            rendered = str(value)
        metrics.append(SummaryMetric(name=name, value=rendered, source=source))
    return metrics


def _judge_findings(judge) -> list[str]:
    if judge is None:
        return []
    findings = [f"verdict={judge.verdict}"]
    for issue in judge.issues[:_MAX_LIST_ITEMS]:
        title = issue.title or issue.id
        findings.append(f"{issue.severity}: {title}")
    return findings


def _bounded(items: list[str]) -> list[str]:
    if len(items) <= _MAX_LIST_ITEMS:
        return items
    omitted = len(items) - _MAX_LIST_ITEMS
    return items[:_MAX_LIST_ITEMS] + [f"... ({omitted} more omitted)"]
