"""PCoderAgent: generate improved candidate source from AnalysisResult.

Does not execute candidates. Does not overwrite baseline.py.
Does not claim improvement — only generated / generation_failed / no_change_required.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from agents.analyzer.models import AnalysisResult, ImprovementAction
from agents.pcoder.hashing import sha256_text
from agents.pcoder.manager import (
    DIFF_FILENAME,
    CANDIDATE_FILENAME,
    next_candidate_id,
    write_candidate_artifacts,
)
from agents.pcoder.models import (
    PROMPT_VERSION,
    ImplementedChange,
    PCoderResult,
    SourceStrategy,
)
from agents.pcoder.policy import filter_prohibited_actions, high_priority_actions_prohibited
from agents.pcoder.prompt_builder import build_pcoder_prompt, prompt_hash
from agents.pcoder.provider import PCoderLLM, load_pcoder_model_config
from agents.pcoder.static_checks import StaticCheckError, check_candidate_source
from agents.pcoder.storage import (
    EVENT_CANDIDATE_SAVED,
    EVENT_CANDIDATE_STATIC_CHECKED,
    EVENT_CANDIDATE_SYNTAX_VALIDATED,
    EVENT_PCODER_FAILED,
    EVENT_PCODER_LLM_COMPLETED,
    EVENT_PCODER_PROMPT_BUILT,
    EVENT_PCODER_STARTED,
)
from shared.llm.factory import build_pcoder_llm
from agents.programmer.fingerprint import spec_hash
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import append_history, utc_now


class PCoderAgent:
    def __init__(
        self,
        llm: PCoderLLM | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        model_name: str | None = None,
        provider: str | None = None,
        models_config_path: Path | str | None = None,
        max_source_chars: int = 40_000,
    ) -> None:
        cfg = load_pcoder_model_config(models_config_path)
        self.llm = llm or build_pcoder_llm(models_config_path)
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.provider = provider or cfg.provider
        self.model_name = model_name or cfg.model
        self.max_source_chars = max_source_chars
        self.force_mutation: bool = False

    def generate_improved_code(
        self,
        spec: DataCenterSpec,
        source_candidate: str,
        analysis: AnalysisResult,
        *,
        source_candidate_id: str = "baseline",
        source_candidate_hash: str | None = None,
        source_strategy: SourceStrategy = "baseline",
        programmer_generation_id: str | None = None,
        analysis_source_candidate_id: str | None = None,
        force_mutation: bool = False,
        variant_mode: bool = False,
        attempt_history: list[dict] | None = None,
    ) -> PCoderResult:
        generation_id = f"pcoder_{uuid4().hex[:12]}"
        now = utc_now()
        digest = spec_hash(spec)
        source_hash = (
            source_candidate_hash
            if source_candidate_hash is not None
            else sha256_text(source_candidate)
        )

        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_PCODER_STARTED,
            {
                "generation_id": generation_id,
                "analysis_id": analysis.analysis_id,
                "source_candidate_id": source_candidate_id,
                "source_strategy": source_strategy,
                "analysis_source_candidate_id": analysis_source_candidate_id,
            },
            revision_number=0,
        )

        error = self._precondition_error(
            spec,
            source_candidate,
            analysis,
            digest,
            source_hash,
            source_candidate_id,
            programmer_generation_id,
            analysis_source_candidate_id,
        )
        if error is not None:
            result = self._failed(
                generation_id=generation_id,
                digest=digest,
                analysis=analysis,
                source_candidate_id=source_candidate_id,
                source_hash=source_hash,
                source_strategy=source_strategy,
                reason=error,
                created_at=now,
            )
            append_history(
                self.runs_dir,
                self.run_id,
                EVENT_PCODER_FAILED,
                {
                    "generation_id": generation_id,
                    "reason": error,
                    "candidate_id": result.candidate_id,
                },
                revision_number=0,
            )
            return result

        mutate = force_mutation or self.force_mutation
        # Variant / force-mutation must still call the LLM even when Analyzer says
        # the current profile needs no repair (collect distinct valid candidates).
        if (
            analysis.recommended_next_action == "no_change_needed"
            and not (variant_mode or mutate)
        ):
            return PCoderResult(
                run_id=self.run_id,
                candidate_id="none",
                generation_id=generation_id,
                status="no_change_required",
                source_candidate_id=source_candidate_id,
                source_candidate_hash=source_hash,
                candidate_hash=None,
                spec_hash=digest,
                analysis_id=analysis.analysis_id,
                source_code="",
                preserved_constraints=[c.description for c in analysis.constraints_to_preserve],
                warnings=["Analyzer recommended no_change_needed; LLM skipped"],
                model_provider=self.provider,
                model_name=self.model_name,
                prompt_version=PROMPT_VERSION,
                source_strategy=source_strategy,
                created_at=now,
            )

        kept_actions, drop_warnings = filter_prohibited_actions(analysis.improvement_actions)
        if high_priority_actions_prohibited(analysis.improvement_actions):
            reason = (
                "all high-priority improvement actions are prohibited "
                "(anti-gaming); refusing generation"
            )
            result = self._failed(
                generation_id=generation_id,
                digest=digest,
                analysis=analysis,
                source_candidate_id=source_candidate_id,
                source_hash=source_hash,
                source_strategy=source_strategy,
                reason=reason,
                created_at=now,
                warnings=drop_warnings,
            )
            append_history(
                self.runs_dir,
                self.run_id,
                EVENT_PCODER_FAILED,
                {"generation_id": generation_id, "reason": reason},
                revision_number=0,
            )
            return result

        # Use filtered actions in prompt context by patching a shallow copy for prompt.
        analysis_for_prompt = analysis.model_copy(
            update={"improvement_actions": kept_actions}
        )
        prompt = build_pcoder_prompt(
            spec,
            source_candidate,
            analysis_for_prompt,
            max_source_chars=self.max_source_chars,
            force_mutation=mutate,
            variant_mode=variant_mode,
            attempt_history=attempt_history,
        )
        self.force_mutation = False
        p_hash = prompt_hash(prompt)
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_PCODER_PROMPT_BUILT,
            {
                "generation_id": generation_id,
                "prompt_hash": p_hash,
                "prompt_chars": len(prompt),
            },
            revision_number=0,
        )

        try:
            generation = self.llm.generate_improved_code(prompt)
        except Exception as exc:  # noqa: BLE001 — surface provider errors
            result = self._failed(
                generation_id=generation_id,
                digest=digest,
                analysis=analysis,
                source_candidate_id=source_candidate_id,
                source_hash=source_hash,
                source_strategy=source_strategy,
                reason=f"LLM error: {exc}",
                created_at=now,
                prompt_hash=p_hash,
                warnings=drop_warnings,
            )
            append_history(
                self.runs_dir,
                self.run_id,
                EVENT_PCODER_FAILED,
                {"generation_id": generation_id, "reason": str(exc)},
                revision_number=0,
            )
            return result

        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_PCODER_LLM_COMPLETED,
            {
                "generation_id": generation_id,
                "implemented_actions": list(generation.implemented_actions),
            },
            revision_number=0,
        )

        warnings = list(drop_warnings) + list(generation.warnings)
        try:
            static_warnings = check_candidate_source(generation.source_code)
            warnings.extend(static_warnings)
        except StaticCheckError as exc:
            result = self._failed(
                generation_id=generation_id,
                digest=digest,
                analysis=analysis,
                source_candidate_id=source_candidate_id,
                source_hash=source_hash,
                source_strategy=source_strategy,
                reason=str(exc),
                created_at=now,
                prompt_hash=p_hash,
                warnings=warnings,
            )
            append_history(
                self.runs_dir,
                self.run_id,
                EVENT_PCODER_FAILED,
                {"generation_id": generation_id, "reason": str(exc)},
                revision_number=0,
            )
            return result

        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_CANDIDATE_SYNTAX_VALIDATED,
            {"generation_id": generation_id},
            revision_number=0,
        )
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_CANDIDATE_STATIC_CHECKED,
            {"generation_id": generation_id, "warnings": static_warnings},
            revision_number=0,
        )

        candidate_id = next_candidate_id(self.runs_dir, self.run_id)
        cand_hash = sha256_text(generation.source_code)
        # Post-LLM mapping/packaging must not crash the optimization loop:
        # turn schema/validation errors into a soft generation_failed so retries continue.
        try:
            changes = _map_implemented_changes(
                generation.implemented_actions,
                analysis.improvement_actions,
            )
            preserved = list(generation.preserved_constraints) or [
                c.description for c in analysis.constraints_to_preserve
            ]
            result = PCoderResult(
                run_id=self.run_id,
                candidate_id=candidate_id,
                generation_id=generation_id,
                status="generated",
                source_candidate_id=source_candidate_id,
                source_candidate_hash=source_hash,
                candidate_hash=cand_hash,
                spec_hash=digest,
                analysis_id=analysis.analysis_id,
                source_code=generation.source_code,
                changes=changes,
                preserved_constraints=preserved,
                warnings=warnings,
                model_provider=self.provider,
                model_name=self.model_name,
                prompt_version=PROMPT_VERSION,
                prompt_hash=p_hash,
                generation_attempt=1,
                source_strategy=source_strategy,
                created_at=now,
            )
            directory = write_candidate_artifacts(
                self.runs_dir,
                result,
                source_before=source_candidate,
                prompt=prompt,
            )
            result = result.model_copy(
                update={
                    "output_file": str(directory / CANDIDATE_FILENAME),
                    "diff_path": str(directory / DIFF_FILENAME),
                }
            )
            # Re-write result JSON with output paths.
            write_candidate_artifacts(
                self.runs_dir,
                result,
                source_before=source_candidate,
                prompt=prompt,
            )
        except Exception as exc:  # noqa: BLE001 — keep opt loop alive
            result = self._failed(
                generation_id=generation_id,
                digest=digest,
                analysis=analysis,
                source_candidate_id=source_candidate_id,
                source_hash=source_hash,
                source_strategy=source_strategy,
                reason=f"post-generation mapping error: {exc}",
                created_at=now,
                prompt_hash=p_hash,
                warnings=warnings,
            )
            append_history(
                self.runs_dir,
                self.run_id,
                EVENT_PCODER_FAILED,
                {"generation_id": generation_id, "reason": str(exc)},
                revision_number=0,
            )
            return result
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_CANDIDATE_SAVED,
            {
                "generation_id": generation_id,
                "candidate_id": candidate_id,
                "candidate_hash": cand_hash,
                "output_file": result.output_file,
            },
            revision_number=0,
        )
        return result

    def _failed(
        self,
        *,
        generation_id: str,
        digest: str,
        analysis: AnalysisResult,
        source_candidate_id: str,
        source_hash: str,
        source_strategy: SourceStrategy,
        reason: str,
        created_at: str,
        prompt_hash: str | None = None,
        warnings: list[str] | None = None,
    ) -> PCoderResult:
        return PCoderResult(
            run_id=self.run_id,
            candidate_id="none",
            generation_id=generation_id,
            status="generation_failed",
            source_candidate_id=source_candidate_id,
            source_candidate_hash=source_hash,
            candidate_hash=None,
            spec_hash=digest,
            analysis_id=analysis.analysis_id,
            source_code="",
            preserved_constraints=[c.description for c in analysis.constraints_to_preserve],
            warnings=list(warnings or []),
            model_provider=self.provider,
            model_name=self.model_name,
            prompt_version=PROMPT_VERSION,
            prompt_hash=prompt_hash,
            source_strategy=source_strategy,
            created_at=created_at,
            error_reason=reason,
        )

    def _precondition_error(
        self,
        spec: DataCenterSpec,
        source_candidate: str,
        analysis: AnalysisResult,
        digest: str,
        source_hash: str,
        source_candidate_id: str,
        programmer_generation_id: str | None,
        analysis_source_candidate_id: str | None = None,
    ) -> str | None:
        if analysis.status != "completed":
            return f"analysis status is {analysis.status!r}, expected completed"
        if not source_candidate.strip():
            return "source candidate is empty"
        if digest != analysis.spec_hash:
            return f"spec_hash mismatch: spec={digest} analysis={analysis.spec_hash}"
        # Caller-supplied hash already applied; re-check content vs computed.
        if sha256_text(source_candidate) != source_hash:
            return "source_candidate_hash does not match source content"
        if analysis_source_candidate_id is not None:
            # Independent strategy: code comes from one candidate, analysis from another.
            if analysis.candidate_id != analysis_source_candidate_id:
                return (
                    f"provenance mismatch: analysis.candidate_id={analysis.candidate_id!r} "
                    f"does not match analysis_source_candidate_id="
                    f"{analysis_source_candidate_id!r}"
                )
            return None
        if not _lineage_ok(
            analysis.candidate_id,
            source_candidate_id,
            programmer_generation_id,
        ):
            return (
                f"provenance mismatch: analysis.candidate_id={analysis.candidate_id!r} "
                f"does not match source_candidate_id={source_candidate_id!r}"
            )
        return None


def _lineage_ok(
    analysis_candidate_id: str,
    source_candidate_id: str,
    programmer_generation_id: str | None,
) -> bool:
    allowed = {source_candidate_id}
    if programmer_generation_id is not None:
        allowed.add(programmer_generation_id)
    if analysis_candidate_id in allowed:
        return True
    # Analyzer sets candidate_id=programmer.generation_id for baseline analyses.
    if source_candidate_id == "baseline" and programmer_generation_id is None:
        return not analysis_candidate_id.startswith("candidate_")
    return False


def _map_implemented_changes(
    implemented_ids: list[str],
    actions: list[ImprovementAction],
) -> list[ImplementedChange]:
    by_id = {a.id: a for a in actions}
    changes: list[ImplementedChange] = []
    for action_id in implemented_ids:
        action = by_id.get(action_id)
        if action is None:
            changes.append(
                ImplementedChange(
                    action_id=action_id,
                    description="(action not found in AnalysisResult)",
                )
            )
            continue
        locations = (
            [action.target_location] if action.target_location else []
        )
        changes.append(
            ImplementedChange(
                action_id=action.id,
                description=action.description,
                affected_locations=locations,
                rationale=action.rationale,
                expected_effect=action.expected_effect,
            )
        )
    return changes
