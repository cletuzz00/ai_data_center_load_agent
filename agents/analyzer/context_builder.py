"""Bounded Analyzer context. Never includes load_profile.csv."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from agents.analyzer.models import CandidateState, EvidenceSummary
from agents.designer.models import DesignerResult
from engine.executor.models import ExecutionResult
from agents.judge.models import JudgeAssessment
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from engine.measured.models import MeasuredValidationResult
from engine.validation.models import ElectricalValidationResult

DEFAULT_MAX_SOURCE_CHARS = 40_000
DEFAULT_MAX_LOG_CHARS = 2_000

_CHECK_LABELS = (
    "data_quality",
    "time_axis",
    "gpu",
    "node",
    "it_power",
    "fleet_envelope",
    "facility",
    "capacity",
    "plausibility",
    "power_factor",
    "reactive_power",
    "ramp_rate",
)


@dataclass
class AnalyzerContext:
    spec_json: str
    candidate_source: str
    source_truncated: bool
    candidate_state: str
    execution_summary: str
    test_summary: str
    electrical_summary: str
    measured_summary: str
    passing_behavior: str
    judge_summary: str
    logs_truncated: bool
    evidence_summary: EvidenceSummary
    metadata: dict = field(default_factory=dict)


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    head = max_chars // 2
    tail = max_chars - head - 80
    omitted = len(text) - head - max(tail, 0)
    body = (
        text[:head]
        + f"\n\n... [TRUNCATED {omitted} chars] ...\n\n"
        + (text[-tail:] if tail > 0 else "")
    )
    return body, True


def build_check_pass_fail(electrical: ElectricalValidationResult) -> dict[str, str]:
    failed = set(electrical.failed_check_names)
    codes = {v.code for v in electrical.blocking_violations}
    result: dict[str, str] = {}
    for name in _CHECK_LABELS:
        if name in failed:
            result[name] = "FAIL"
            continue
        # Map common violation codes to checks
        code_map = {
            "gpu": {"GPU_POWER_MODEL_MISMATCH", "GPU_UTILIZATION_OUT_OF_BOUNDS", "GPU_POWER_BELOW_IDLE", "GPU_POWER_ABOVE_MAX"},
            "node": {"NODE_POWER_MISMATCH"},
            "it_power": {"IT_POWER_MISMATCH", "NEGATIVE_ACTIVE_POWER"},
            "fleet_envelope": {"IT_POWER_BELOW_FLEET_IDLE", "IT_POWER_ABOVE_FLEET_MAX"},
            "facility": {"FACILITY_POWER_MISMATCH", "FACILITY_POWER_BELOW_IT_POWER", "PUE_MISMATCH", "INVALID_PUE"},
            "capacity": {"SITE_CAPACITY_EXCEEDED"},
            "plausibility": {
                "PROFILE_CONSTANT",
                "UTILIZATION_TOO_FLAT",
                "LOAD_FACTOR_OUT_OF_RANGE",
                "CAPACITY_PINNED",
                "PROFILE_WHITE_NOISE",
                "RAMP_FRACTION_OUT_OF_RANGE",
                "WORKLOAD_MEAN_UTIL_MISMATCH",
            },
            "power_factor": {"APPARENT_POWER_MISMATCH", "INVALID_POWER_FACTOR"},
            "reactive_power": {"REACTIVE_POWER_MISMATCH"},
            "ramp_rate": {"RAMP_RATE_EXCEEDED"},
            "data_quality": {"MISSING_REQUIRED_COLUMN", "NAN_DETECTED", "INFINITE_VALUE", "NON_MONOTONIC_TIME"},
            "time_axis": {"INVALID_TIMESTEP", "NON_MONOTONIC_TIME"},
        }
        if codes & code_map.get(name, set()):
            result[name] = "FAIL"
        elif not electrical.passed and electrical.status == "validation_error":
            result[name] = "N/A"
        else:
            result[name] = "PASS"
    return result


def build_analyzer_context(
    *,
    spec: DataCenterSpec,
    candidate_source: str,
    programmer_result: ProgrammerResult,
    designer_result: DesignerResult,
    execution_result: ExecutionResult,
    electrical: ElectricalValidationResult,
    judge: JudgeAssessment,
    candidate_state: CandidateState,
    measured_validation: MeasuredValidationResult | None = None,
    max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS,
    max_log_chars: int = DEFAULT_MAX_LOG_CHARS,
) -> AnalyzerContext:
    del programmer_result  # used via candidate_source / provenance elsewhere
    source_text, source_truncated = truncate_text(candidate_source, max_source_chars)
    check_pf = build_check_pass_fail(electrical)
    logs_truncated = False

    exec_payload: dict = {
        "status": execution_result.status,
        "execution_id": execution_result.execution_id,
        "program_return_code": execution_result.program_return_code,
        "test_return_code": execution_result.test_return_code,
        "tests_collected": execution_result.tests_collected,
        "tests_passed": execution_result.tests_passed,
        "tests_failed": execution_result.tests_failed,
        "load_profile_path": execution_result.load_profile_path,
        "warnings": execution_result.warnings,
    }
    if execution_result.status != "success":
        stderr, t1 = truncate_text(execution_result.program_stderr, max_log_chars)
        stdout, t2 = truncate_text(execution_result.program_stdout, max_log_chars)
        t_err, t3 = truncate_text(execution_result.test_stderr, max_log_chars)
        logs_truncated = t1 or t2 or t3
        exec_payload["program_stderr_excerpt"] = stderr
        exec_payload["program_stdout_excerpt"] = stdout
        exec_payload["test_stderr_excerpt"] = t_err

    test_payload = {
        "tests_passed": execution_result.tests_passed,
        "tests_failed": execution_result.tests_failed,
        "design_id": designer_result.design_id,
        "test_plan_ids": [t.id for t in designer_result.test_plan.tests],
        "test_categories": [t.category for t in designer_result.test_plan.tests],
    }
    if execution_result.status == "tests_failed":
        excerpt, trunc = truncate_text(execution_result.test_stdout, max_log_chars)
        logs_truncated = logs_truncated or trunc
        test_payload["test_stdout_excerpt"] = excerpt

    metrics = electrical.metrics
    electrical_payload = {
        "validation_id": electrical.validation_id,
        "status": electrical.status,
        "passed": electrical.passed,
        "score": electrical.score,
        "blocking_violations": [
            {"code": v.code, "message": v.message} for v in electrical.blocking_violations
        ],
        "warnings": [{"code": v.code, "message": v.message} for v in electrical.warnings],
        "failed_check_names": electrical.failed_check_names,
        "metrics": {
            "peak_facility_power_mw": metrics.peak_facility_power_mw,
            "site_capacity_mw": metrics.site_capacity_mw,
            "peak_capacity_utilization_percent": metrics.peak_capacity_utilization_percent,
            "average_pue_observed": metrics.average_pue_observed,
        },
        "check_pass_fail": check_pf,
    }

    passing_lines = [f"{name}: {status}" for name, status in check_pf.items()]
    passing_behavior = (
        "Do not unnecessarily alter PASSING components.\n"
        + "\n".join(passing_lines)
    )

    judge_payload = {
        "judge_id": judge.judge_id,
        "status": judge.status,
        "verdict": judge.verdict,
        "issues": [
            {
                "id": i.id,
                "category": i.category,
                "severity": i.severity,
                "title": i.title,
            }
            for i in judge.issues
        ],
        "recommendations": [
            {"priority": r.priority, "target": r.target, "description": r.description}
            for r in judge.recommendations
        ],
        "missing_requirements": judge.requirement_coverage.missing_requirements,
        "test_important_gaps": judge.test_assessment.important_gaps,
    }

    measured_payload = _measured_payload(measured_validation)

    evidence = EvidenceSummary(
        execution_status=execution_result.status,
        tests_passed=execution_result.tests_passed,
        tests_failed=execution_result.tests_failed,
        electrical_passed=bool(electrical.passed),
        electrical_score=electrical.score,
        blocking_violation_codes=[v.code for v in electrical.blocking_violations],
        judge_verdict=judge.verdict,
        judge_status=judge.status,
        source_truncated=source_truncated,
        logs_truncated=logs_truncated,
        check_pass_fail=check_pf,
    )

    return AnalyzerContext(
        spec_json=json.dumps(spec.model_dump(mode="json"), sort_keys=True, indent=2),
        candidate_source=source_text,
        source_truncated=source_truncated,
        candidate_state=candidate_state,
        execution_summary=json.dumps(exec_payload, sort_keys=True, indent=2),
        test_summary=json.dumps(test_payload, sort_keys=True, indent=2),
        electrical_summary=json.dumps(electrical_payload, sort_keys=True, indent=2),
        measured_summary=json.dumps(measured_payload, sort_keys=True, indent=2),
        passing_behavior=passing_behavior,
        judge_summary=json.dumps(judge_payload, sort_keys=True, indent=2),
        logs_truncated=logs_truncated,
        evidence_summary=evidence,
        metadata={
            "source_truncated": source_truncated,
            "logs_truncated": logs_truncated,
            "design_id": designer_result.design_id,
            "measured_enabled": measured_validation is not None,
        },
    )


def _measured_payload(measured: MeasuredValidationResult | None) -> dict:
    if measured is None:
        return {"enabled": False}
    score = measured.realism_score
    series = measured.series
    components = []
    if score is not None:
        components = [
            {
                "name": c.name,
                "relative_error": c.relative_error,
                "included": c.included,
            }
            for c in score.components
        ]
    return {
        "enabled": True,
        "passed": measured.passed,
        "blocking": measured.blocking,
        "soft_guide": measured.soft_guide,
        "code": measured.code,
        "message": measured.message,
        "dataset_id": measured.dataset_id,
        "best_peer_id": measured.best_peer_id,
        "measured_best_distance": measured.measured_best_distance,
        "scale_ratio": measured.scale_ratio,
        "absolute_mw_gated": measured.absolute_mw_gated,
        "comparable": measured.comparable,
        "reference_only": measured.reference_only,
        "realism_distance": None if score is None else score.realism_distance,
        "components": components,
        "peers": [
            {
                "dataset_id": p.dataset_id,
                "similarity": p.similarity,
                "realism_distance": p.realism_distance,
                "shape_only": p.shape_only,
                "peer_kind": p.peer_kind,
                "selected": p.selected,
            }
            for p in measured.peers
        ],
        "series": None
        if series is None
        else {
            "n_samples": series.n_samples,
            "normalized_rmse": series.normalized_rmse,
            "pearson_correlation": series.pearson_correlation,
            "window_start_seconds": series.window_start_seconds,
            "window_end_seconds": series.window_end_seconds,
            "excerpt_candidate": series.excerpt_candidate,
            "excerpt_reference": series.excerpt_reference,
        },
        "repair_hints": measured.repair_hints,
        "notes": measured.notes,
    }
