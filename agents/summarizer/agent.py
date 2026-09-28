"""SummarizerAgent: LLM narrative over trusted SummaryContext."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from engine.optimization.models import CandidateEvaluation, OptimizationResult
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import append_history, utc_now
from engine.selection.models import SelectionResult
from agents.summarizer.context_builder import build_summary_context, resolve_selected_evaluation
from agents.summarizer.models import (
    PROMPT_VERSION,
    SummarizerGeneration,
    SummaryContext,
    SummaryResult,
)
from agents.summarizer.prompt_builder import build_summarizer_prompt, prompt_hash
from agents.summarizer.provider import SummarizerLLM, load_summarizer_model_config
from agents.summarizer.storage import (
    EVENT_SUMMARIZER_COMPLETED,
    EVENT_SUMMARIZER_FAILED,
    EVENT_SUMMARIZER_LLM_COMPLETED,
    EVENT_SUMMARIZER_PROMPT_BUILT,
    EVENT_SUMMARIZER_STARTED,
    write_summarizer_artifacts,
)


class SummarizerAgent:
    """Produces explanatory SummaryResult. Never invents authoritative metrics."""

    def __init__(
        self,
        llm: SummarizerLLM | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        model_name: str | None = None,
        provider: str | None = None,
        models_config_path: Path | str | None = None,
    ) -> None:
        from shared.llm.factory import build_summarizer_llm

        cfg = load_summarizer_model_config(models_config_path)
        self.llm = llm or build_summarizer_llm(models_config_path)
        self.runs_dir = runs_dir
        self.run_id = run_id
        self.provider = provider or cfg.provider
        self.model_name = model_name or cfg.model

    def summarize(
        self,
        spec: DataCenterSpec,
        optimization_result: OptimizationResult,
        selection_result: SelectionResult,
        selected_evaluation: CandidateEvaluation | None = None,
    ) -> SummaryResult:
        summary_id = f"summary_{uuid4().hex[:12]}"
        run_id = self.run_id or optimization_result.run_id
        now = utc_now()

        append_history(
            self.runs_dir,
            run_id,
            EVENT_SUMMARIZER_STARTED,
            {
                "summary_id": summary_id,
                "selection_id": selection_result.selection_id,
                "optimization_id": optimization_result.optimization_id,
            },
            revision_number=0,
        )

        evaluation = selected_evaluation or resolve_selected_evaluation(
            optimization_result, selection_result
        )
        context = build_summary_context(
            spec,
            optimization_result,
            selection_result,
            evaluation,
        )
        prompt = build_summarizer_prompt(context)
        digest = prompt_hash(prompt)

        append_history(
            self.runs_dir,
            run_id,
            EVENT_SUMMARIZER_PROMPT_BUILT,
            {"summary_id": summary_id, "prompt_hash": digest},
            revision_number=0,
        )

        generation: SummarizerGeneration | None = None
        error_reason: str | None = None
        try:
            generation = self.llm.summarize(prompt)
            append_history(
                self.runs_dir,
                run_id,
                EVENT_SUMMARIZER_LLM_COMPLETED,
                {"summary_id": summary_id},
                revision_number=0,
            )
        except Exception as exc:  # noqa: BLE001 — policy A: continue with failure status
            error_reason = str(exc)
            append_history(
                self.runs_dir,
                run_id,
                EVENT_SUMMARIZER_FAILED,
                {"summary_id": summary_id, "error_reason": error_reason},
                revision_number=0,
            )

        result = _assemble_result(
            run_id=run_id,
            summary_id=summary_id,
            context=context,
            generation=generation,
            provider=self.provider,
            model_name=self.model_name,
            prompt_digest=digest,
            created_at=now,
            error_reason=error_reason,
        )
        write_summarizer_artifacts(
            self.runs_dir,
            result,
            context=context,
            prompt=prompt,
            raw_response=None if generation is None else generation.model_dump_json(),
        )
        append_history(
            self.runs_dir,
            run_id,
            EVENT_SUMMARIZER_COMPLETED,
            {
                "summary_id": summary_id,
                "status": result.status,
                "selected_candidate_id": result.selected_candidate_id,
            },
            revision_number=0,
        )
        return result


def _assemble_result(
    *,
    run_id: str,
    summary_id: str,
    context: SummaryContext,
    generation: SummarizerGeneration | None,
    provider: str,
    model_name: str,
    prompt_digest: str,
    created_at: str,
    error_reason: str | None,
) -> SummaryResult:
    status = (
        "completed"
        if generation is not None and error_reason is None
        else "summary_failed"
    )
    prose = generation or SummarizerGeneration()
    return SummaryResult(
        run_id=run_id,
        summary_id=summary_id,
        status=status,
        executive_summary=prose.executive_summary,
        request_summary=prose.request_summary,
        optimization_summary=prose.optimization_summary,
        selection_summary=prose.selection_summary,
        validation_summary=prose.validation_summary,
        important_metrics=list(context.important_metrics),
        major_improvements=list(prose.major_improvements),
        remaining_warnings=(
            list(prose.remaining_warnings)
            if prose.remaining_warnings
            else list(context.important_warnings)
        ),
        assumptions_and_limitations=list(prose.assumptions_and_limitations),
        artifact_description=prose.artifact_description,
        selected_candidate_id=context.selected_candidate_id,
        selected_candidate_hash=context.selected_candidate_hash,
        engineering_validation_status=context.engineering_validation_status,
        deterministic_validation_passed=context.deterministic_validation_passed,
        selection_status=context.selection_status,
        model_provider=provider,
        model_name=model_name,
        prompt_version=PROMPT_VERSION,
        prompt_hash=prompt_digest,
        context_metadata={
            "optimization_id": context.optimization_id,
            "selection_id": context.selection_id,
            "execution_id": context.execution_id,
            "validation_id": context.validation_id,
            "spec_hash": context.spec_hash,
        },
        error_reason=error_reason,
        created_at=created_at,
    )
