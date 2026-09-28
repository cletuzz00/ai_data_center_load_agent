"""Deterministic selection tables and markdown reports. No LLM."""

from __future__ import annotations

from engine.selection.models import (
    CandidateComparisonRecord,
    CandidateEligibility,
    SelectionResult,
)


def format_comparison_table(
    eligibility: list[CandidateEligibility],
    records: list[CandidateComparisonRecord],
) -> str:
    by_id = {e.candidate_id: e for e in eligibility}
    header = (
        f"{'Candidate':<16}{'Eligible':<10}{'Tests':<8}{'Electrical':<12}"
        f"{'Score':<8}{'Warnings':<10}{'Capacity':<10}{'Ramp':<8}"
    )
    lines = [header, "-" * len(header)]
    for record in records:
        elig = by_id.get(record.candidate_id)
        eligible = "Yes" if record.eligible else "No"
        tests = "Pass" if (elig and elig.tests_passed) else "Fail"
        electrical = "Pass" if (elig and elig.electrical_validation_passed) else "Fail"
        score = "n/a" if record.electrical_score is None else f"{record.electrical_score:.0f}"
        capacity = (
            "n/a"
            if record.capacity_utilization_percent is None
            else f"{record.capacity_utilization_percent:.0f}%"
        )
        ramp = (
            "n/a"
            if record.peak_ramp_mw_per_min is None
            else f"{record.peak_ramp_mw_per_min:.1f}"
        )
        lines.append(
            f"{record.candidate_id:<16}"
            f"{eligible:<10}"
            f"{tests:<8}"
            f"{electrical:<12}"
            f"{score:<8}"
            f"{record.warning_count:<10}"
            f"{capacity:<10}"
            f"{ramp:<8}"
        )
    return "\n".join(lines)


def build_selection_report(result: SelectionResult) -> str:
    lines = [
        "# Candidate Selection Report",
        "",
        f"- run_id: `{result.run_id}`",
        f"- selection_id: `{result.selection_id}`",
        f"- optimization_id: `{result.optimization_id}`",
        f"- status: `{result.status}`",
        f"- policy_version: `{result.policy_version}`",
        f"- policy_hash: `{result.policy_hash}`",
        "",
        "## Comparison",
        "",
        "```",
        format_comparison_table(result.eligibility_results, result.comparison_records),
        "```",
        "",
    ]
    if result.status == "selected":
        lines.extend(
            [
                f"**Selected:** `{result.selected_candidate_id}`",
                "",
                f"**Reason:** {result.selection_reason}",
                "",
            ]
        )
        if result.selected_candidate_path:
            lines.append(f"**Artifact reference:** `{result.selected_candidate_path}`")
            lines.append("")
    elif result.status == "no_eligible_candidate":
        lines.extend(
            [
                "**Selected:** none",
                "",
                f"**Reason:** {result.selection_reason}",
                "",
            ]
        )
        if result.best_diagnostic_candidate_id:
            lines.append(
                f"**Best diagnostic (invalid) candidate:** "
                f"`{result.best_diagnostic_candidate_id}`"
            )
            lines.append("")
    else:
        lines.extend(
            [
                f"**Error:** {result.error_reason or result.selection_reason}",
                "",
            ]
        )
    return "\n".join(lines) + "\n"
