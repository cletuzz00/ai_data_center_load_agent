"""Deterministic Markdown/JSON report builders for the final package."""

from __future__ import annotations

from typing import Any

from engine.optimization.models import OptimizationResult
from engine.selection.models import SelectionResult
from agents.summarizer.models import SummaryResult


def build_optimization_summary_payload(
    optimization_result: OptimizationResult,
    selection_result: SelectionResult,
) -> dict[str, Any]:
    evaluated_ids = [e.candidate_id for e in optimization_result.evaluations]
    return {
        "run_id": optimization_result.run_id,
        "optimization_id": optimization_result.optimization_id,
        "strategy": optimization_result.strategy,
        "iterations_completed": optimization_result.iterations_completed,
        "stop_reason": optimization_result.stop_reason,
        "baseline_candidate_id": optimization_result.baseline_candidate_id,
        "generated_candidate_ids": list(optimization_result.generated_candidate_ids),
        "evaluated_candidate_ids": evaluated_ids,
        "valid_candidate_ids": list(optimization_result.valid_candidate_ids),
        "failed_candidate_ids": list(optimization_result.failed_candidate_ids),
        "selected_candidate_id": selection_result.selected_candidate_id,
        "selection_status": selection_result.status,
        "selection_reason": selection_result.selection_reason,
        "comparison_records": [
            r.model_dump(mode="json") for r in selection_result.comparison_records
        ],
        "eligibility_results": [
            r.model_dump(mode="json") for r in selection_result.eligibility_results
        ],
    }


def render_optimization_summary_md(payload: dict[str, Any]) -> str:
    lines = [
        "# Optimization Summary",
        "",
        "## DETERMINISTIC RESULT",
        "",
        f"- run_id: `{payload['run_id']}`",
        f"- optimization_id: `{payload['optimization_id']}`",
        f"- strategy: `{payload['strategy']}`",
        f"- iterations_completed: {payload['iterations_completed']}",
        f"- stop_reason: `{payload['stop_reason']}`",
        f"- baseline: `{payload['baseline_candidate_id']}`",
        f"- selection_status: `{payload['selection_status']}`",
        f"- selected_candidate_id: `{payload.get('selected_candidate_id')}`",
        "",
        "## Candidate comparison",
        "",
        "| Candidate | Eligible | Score | Warnings | Judge |",
        "|---|---|---|---|---|",
    ]
    for record in payload.get("comparison_records") or []:
        lines.append(
            "| {cid} | {elig} | {score} | {warn} | {judge} |".format(
                cid=record.get("candidate_id"),
                elig="yes" if record.get("eligible") else "no",
                score=_fmt(record.get("electrical_score")),
                warn=record.get("warning_count"),
                judge=record.get("judge_verdict") or "n/a",
            )
        )
    lines.extend(
        [
            "",
            "## Selection reason",
            "",
            str(payload.get("selection_reason") or ""),
            "",
        ]
    )
    return "\n".join(lines)


def render_final_summary_md(summary: SummaryResult) -> str:
    metric_lines = []
    for metric in summary.important_metrics:
        metric_lines.append(f"- **{metric.name}**: {metric.value} _(source: `{metric.source}`)_")
    if not metric_lines:
        metric_lines = ["- (none)"]

    def bullets(items: list[str]) -> list[str]:
        if not items:
            return ["- (none)"]
        return [f"- {item}" for item in items]

    lines = [
        "# Agentic AI Data-Center Load Model",
        "",
        "## Executive Summary",
        "",
        "### LLM NARRATIVE" if summary.narrative_generated_by.startswith("Summarizer") else "### DETERMINISTIC RESULT",
        "",
        summary.executive_summary or "(empty)",
        "",
        "## Requested System",
        "",
        summary.request_summary or "(empty)",
        "",
        "## Optimization Process",
        "",
        summary.optimization_summary or "(empty)",
        "",
        "## Selected Candidate",
        "",
        "### DETERMINISTIC RESULT",
        "",
        f"- selected_candidate_id: `{summary.selected_candidate_id}`",
        f"- selected_candidate_hash: `{summary.selected_candidate_hash}`",
        f"- selection_status: `{summary.selection_status}`",
        "",
        "### LLM NARRATIVE",
        "",
        summary.selection_summary or "(empty)",
        "",
        "## Electrical Validation",
        "",
        "### DETERMINISTIC RESULT",
        "",
        f"- engineering_validation_status: `{summary.engineering_validation_status}`",
        f"- deterministic_validation_passed: `{summary.deterministic_validation_passed}`",
        "",
        "### LLM NARRATIVE",
        "",
        summary.validation_summary or "(empty)",
        "",
        "## Key Metrics",
        "",
        "### DETERMINISTIC RESULT",
        "",
        *metric_lines,
        "",
        "## Improvements Made",
        "",
        *bullets(list(summary.major_improvements)),
        "",
        "## Remaining Warnings",
        "",
        *bullets(list(summary.remaining_warnings)),
        "",
        "## Assumptions and Limitations",
        "",
        *bullets(list(summary.assumptions_and_limitations)),
        "",
        "## Final Artifacts",
        "",
        summary.artifact_description or "(see package README)",
        "",
        f"_narrative_generated_by: {summary.narrative_generated_by}_",
        f"_authoritative_metrics_source: {summary.authoritative_metrics_source}_",
        "",
    ]
    return "\n".join(lines)


def render_package_readme(
    *,
    selected_candidate_id: str | None,
    selection_status: str,
    engineering_validation_status: str,
    has_generator: bool,
) -> str:
    generator_note = (
        "`final_load_generator.py` is the exact selected candidate source."
        if has_generator
        else "No final generator is included because no eligible candidate was selected."
    )
    return "\n".join(
        [
            "# Final package",
            "",
            "Deterministic deliverable produced by the Finalizer.",
            "",
            "## Contents",
            "",
            "- `specification.json` — canonical DataCenterSpec",
            "- `metrics.json` — deterministic electrical metrics (when selected)",
            "- `validation_report.*` — ElectricalValidator report (when selected)",
            "- `optimization_summary.*` — OptimizationResult + SelectionResult",
            "- `final_summary.*` — narrative summary (LLM or fallback)",
            "- `manifest.json` — integrity hashes for every artifact",
            "",
            "## Selection",
            "",
            f"- selection_status: `{selection_status}`",
            f"- selected_candidate_id: `{selected_candidate_id}`",
            f"- engineering_validation_status: `{engineering_validation_status}`",
            "",
            "## Generator",
            "",
            generator_note,
            "",
            "Do not treat LLM narrative as authoritative for metrics or pass/fail.",
            "",
        ]
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)
