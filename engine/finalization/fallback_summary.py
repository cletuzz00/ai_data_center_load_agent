"""Deterministic fallback SummaryResult when Summarizer LLM fails or is absent."""

from __future__ import annotations

from agents.requirements.storage import utc_now
from agents.summarizer.context_builder import build_summary_context
from agents.summarizer.models import SummaryResult
from engine.optimization.models import CandidateEvaluation, OptimizationResult
from agents.requirements.schema import DataCenterSpec
from engine.selection.models import SelectionResult


def build_fallback_summary(
    spec: DataCenterSpec,
    optimization_result: OptimizationResult,
    selection_result: SelectionResult,
    selected_evaluation: CandidateEvaluation | None = None,
    *,
    reason: str = "Summarizer unavailable; deterministic fallback summary used.",
) -> SummaryResult:
    context = build_summary_context(
        spec,
        optimization_result,
        selection_result,
        selected_evaluation,
    )
    if selection_result.status == "no_eligible_candidate":
        executive = (
            "No candidate satisfied required hard validation gates. "
            "A diagnostic package was prepared without a final load generator."
        )
        selection = (
            "Selection status is no_eligible_candidate. "
            f"Reason: {selection_result.selection_reason}"
        )
        validation = "Engineering validation did not pass for any eligible candidate."
    elif selection_result.status == "selected" and context.selected_candidate_id:
        peak = context.peak_facility_power_mw
        capacity = context.site_capacity_mw
        score = context.electrical_score
        peak_txt = "n/a" if peak is None else f"{peak:.6g} MW"
        capacity_txt = "n/a" if capacity is None else f"{capacity:.6g} MW"
        score_txt = "n/a" if score is None else f"{score:.6g}"
        executive = (
            f"Candidate {context.selected_candidate_id} was selected from "
            f"{context.candidates_evaluated} evaluated candidates. "
            f"It passed software tests and deterministic electrical validation "
            f"with an electrical score of {score_txt}. "
            f"Peak facility demand was {peak_txt} against a site capacity of {capacity_txt}."
        )
        selection = (
            f"Selected {context.selected_candidate_id}. "
            f"Reason: {selection_result.selection_reason}"
        )
        validation = (
            f"Deterministic electrical validation status: "
            f"{context.engineering_validation_status}."
        )
    else:
        executive = (
            f"Finalization could not identify a valid selected candidate "
            f"(selection status={selection_result.status})."
        )
        selection = selection_result.selection_reason or selection_result.status
        validation = "Engineering validation status unavailable."

    return SummaryResult(
        run_id=optimization_result.run_id,
        summary_id="summary_fallback",
        status="summary_failed",
        executive_summary=executive,
        request_summary=(
            "Canonical DataCenterSpec was used for evaluation "
            f"(spec_hash={context.spec_hash[:12]}…)."
        ),
        optimization_summary=(
            f"Strategy={context.optimization_strategy}; "
            f"stop_reason={context.optimization_stop_reason}; "
            f"generated={context.candidates_generated}; "
            f"evaluated={context.candidates_evaluated}."
        ),
        selection_summary=selection,
        validation_summary=validation,
        important_metrics=list(context.important_metrics),
        major_improvements=[],
        remaining_warnings=list(context.important_warnings),
        assumptions_and_limitations=[
            reason,
            "Authoritative metrics come from ElectricalValidationResult.",
            "This narrative was generated without an LLM.",
        ],
        artifact_description=(
            "Final package artifacts are produced by the deterministic Finalizer."
        ),
        selected_candidate_id=context.selected_candidate_id,
        selected_candidate_hash=context.selected_candidate_hash,
        engineering_validation_status=context.engineering_validation_status,
        deterministic_validation_passed=context.deterministic_validation_passed,
        selection_status=context.selection_status,
        narrative_generated_by="Finalizer.fallback_summary",
        model_provider="none",
        model_name="deterministic_fallback",
        prompt_version="fallback_v1",
        context_metadata={
            "optimization_id": context.optimization_id,
            "selection_id": context.selection_id,
            "fallback_reason": reason,
        },
        error_reason=reason,
        created_at=utc_now(),
    )
