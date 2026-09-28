"""Bounded context summaries for the Judge prompt. Never include load_profile.csv."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from agents.designer.models import DesignerResult
from engine.executor.models import ExecutionResult
from agents.judge.models import HardGateSummary
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from engine.validation.models import ElectricalValidationResult

DEFAULT_MAX_SOURCE_CHARS = 40_000
DEFAULT_MAX_TEST_FILES = 2
DEFAULT_MAX_TEST_FILE_CHARS = 4_000
DEFAULT_MAX_LOG_CHARS = 2_000


@dataclass
class JudgeContext:
    spec_json: str
    baseline_source: str
    source_truncated: bool
    test_plan_summary: str
    test_excerpts: str
    tests_truncated: bool
    execution_summary: str
    logs_truncated: bool
    electrical_summary: str
    hard_gate_summary: str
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


def build_judge_context(
    *,
    spec: DataCenterSpec,
    programmer_result: ProgrammerResult,
    designer_result: DesignerResult,
    execution_result: ExecutionResult,
    electrical: ElectricalValidationResult,
    hard_gates: HardGateSummary,
    baseline_source: str | None = None,
    max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS,
    max_test_files: int = DEFAULT_MAX_TEST_FILES,
    max_test_file_chars: int = DEFAULT_MAX_TEST_FILE_CHARS,
    max_log_chars: int = DEFAULT_MAX_LOG_CHARS,
    runs_dir: str | Path | None = None,
) -> JudgeContext:
    source = baseline_source if baseline_source is not None else programmer_result.source_code
    source_text, source_truncated = truncate_text(source, max_source_chars)

    plan = designer_result.test_plan
    plan_rows = [
        {
            "id": t.id,
            "name": t.name,
            "category": t.category,
            "purpose": t.purpose,
            "blocking": t.blocking,
        }
        for t in plan.tests
    ]
    test_plan_summary = json.dumps(
        {
            "baseline_generation_id": plan.baseline_generation_id,
            "spec_hash": plan.spec_hash,
            "tests": plan_rows,
            "warnings": plan.warnings,
        },
        sort_keys=True,
        indent=2,
    )

    excerpts: list[str] = []
    tests_truncated = False
    for rel in designer_result.generated_test_files[:max_test_files]:
        content = _read_test_file(runs_dir, designer_result, rel)
        if content is None:
            excerpts.append(f"### {rel}\n(unavailable)")
            continue
        clipped, trunc = truncate_text(content, max_test_file_chars)
        tests_truncated = tests_truncated or trunc
        excerpts.append(f"### {rel}\n{clipped}")
    if len(designer_result.generated_test_files) > max_test_files:
        tests_truncated = True
        excerpts.append(
            f"(omitted {len(designer_result.generated_test_files) - max_test_files} additional test files)"
        )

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
    logs_truncated = False
    if execution_result.status != "success":
        stdout, t1 = truncate_text(execution_result.program_stdout, max_log_chars)
        stderr, t2 = truncate_text(execution_result.program_stderr, max_log_chars)
        t_stdout, t3 = truncate_text(execution_result.test_stdout, max_log_chars)
        t_stderr, t4 = truncate_text(execution_result.test_stderr, max_log_chars)
        logs_truncated = t1 or t2 or t3 or t4
        exec_payload["program_stdout_excerpt"] = stdout
        exec_payload["program_stderr_excerpt"] = stderr
        exec_payload["test_stdout_excerpt"] = t_stdout
        exec_payload["test_stderr_excerpt"] = t_stderr

    metrics = electrical.metrics
    electrical_summary = json.dumps(
        {
            "validation_id": electrical.validation_id,
            "status": electrical.status,
            "passed": electrical.passed,
            "score": electrical.score,
            "blocking_violations": [
                {"code": v.code, "message": v.message, "blocking": v.blocking}
                for v in electrical.blocking_violations
            ],
            "warnings": [
                {"code": v.code, "message": v.message} for v in electrical.warnings
            ],
            "metrics": {
                "peak_facility_power_mw": metrics.peak_facility_power_mw,
                "site_capacity_mw": metrics.site_capacity_mw,
                "peak_capacity_utilization_percent": metrics.peak_capacity_utilization_percent,
                "average_pue_observed": metrics.average_pue_observed,
                "peak_ramp_mw_per_min": metrics.peak_ramp_mw_per_min,
                "total_energy_mwh": metrics.total_energy_mwh,
            },
        },
        sort_keys=True,
        indent=2,
    )

    return JudgeContext(
        spec_json=json.dumps(spec.model_dump(mode="json"), sort_keys=True, indent=2),
        baseline_source=source_text,
        source_truncated=source_truncated,
        test_plan_summary=test_plan_summary,
        test_excerpts="\n\n".join(excerpts) if excerpts else "(none)",
        tests_truncated=tests_truncated,
        execution_summary=json.dumps(exec_payload, sort_keys=True, indent=2),
        logs_truncated=logs_truncated,
        electrical_summary=electrical_summary,
        hard_gate_summary=hard_gates.model_dump_json(indent=2),
        metadata={
            "source_truncated": source_truncated,
            "tests_truncated": tests_truncated,
            "logs_truncated": logs_truncated,
            "programmer_generation_id": programmer_result.generation_id,
            "design_id": designer_result.design_id,
        },
    )


def _read_test_file(
    runs_dir: str | Path | None,
    designer_result: DesignerResult,
    relative_path: str,
) -> str | None:
    candidates: list[Path] = []
    rel = Path(relative_path)
    if rel.is_file():
        return rel.read_text(encoding="utf-8")
    if runs_dir is not None:
        root = Path(runs_dir) / designer_result.run_id / "designer" / designer_result.design_id
        candidates.append(root / relative_path)
        candidates.append(root / "tests" / Path(relative_path).name)
    for path in candidates:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return None
