"""AnalyzerAgent: diagnose candidate and plan remediations for PCoder.

Does not write improved source. Does not mutate candidate artifacts.
Does not override deterministic ExecutionResult / ElectricalValidationResult.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

from agents.analyzer.candidate_state import compute_candidate_state, seed_recommended_next_action
from agents.analyzer.context_builder import build_analyzer_context
from agents.analyzer.models import (
    PROMPT_VERSION,
    AnalysisResult,
    AnalyzerLLMResponse,
    EvidenceSummary,
    ImprovementAction,
    RootCause,
)
from agents.analyzer.policy import filter_prohibited_actions
from agents.analyzer.prompt_builder import build_analyzer_prompt, prompt_hash
from agents.analyzer.provider import AnalyzerLLM, load_analyzer_model_config
from agents.analyzer.storage import (
    EVENT_ANALYSIS_FAILED,
    EVENT_ANALYSIS_STARTED,
    EVENT_ANALYSIS_VALIDATED,
    EVENT_ANALYZER_LLM_COMPLETED,
    EVENT_ANALYZER_PROMPT_BUILT,
    write_analysis_artifacts,
)
from agents.designer.models import DesignerResult
from engine.executor.models import ExecutionResult
from agents.judge.models import JudgeAssessment
from shared.llm.factory import build_analyzer_llm
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import append_history, utc_now
from engine.validation.models import ElectricalValidationResult


class AnalyzerAgent:
    def __init__(
        self,
        llm: AnalyzerLLM | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        model_name: str | None = None,
        provider: str | None = None,
        models_config_path: Path | str | None = None,
        max_source_chars: int = 40_000,
    ) -> None:
        cfg = load_analyzer_model_config(models_config_path)
        self.llm = llm or build_analyzer_llm(models_config_path)
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.provider = provider or cfg.provider
        self.model_name = model_name or cfg.model
        self.max_source_chars = max_source_chars

    def analyze(
        self,
        spec: DataCenterSpec,
        programmer_result: ProgrammerResult,
        designer_result: DesignerResult,
        execution_result: ExecutionResult,
        validation_result: ElectricalValidationResult,
        judge_assessment: JudgeAssessment,
        *,
        candidate_source: str | None = None,
        candidate_id: str | None = None,
        measured_validation=None,
    ) -> AnalysisResult:
        analysis_id = f"analysis_{uuid4().hex[:12]}"
        now = utc_now()
        digest = spec_hash(spec)
        source = candidate_source if candidate_source is not None else programmer_result.source_code
        source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        analyzed_candidate_id = candidate_id or programmer_result.generation_id

        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_ANALYSIS_STARTED,
            {
                "analysis_id": analysis_id,
                "execution_id": execution_result.execution_id,
                "validation_id": validation_result.validation_id,
                "judge_id": judge_assessment.judge_id,
            },
            revision_number=0,
        )

        error = _precondition_error(
            spec,
            programmer_result,
            designer_result,
            execution_result,
            validation_result,
            judge_assessment,
            digest,
            source,
        )
        if error is not None:
            result = self._error_result(
                analysis_id=analysis_id,
                digest=digest,
                programmer_result=programmer_result,
                execution_result=execution_result,
                validation_result=validation_result,
                judge_assessment=judge_assessment,
                reason=error,
                created_at=now,
                source_hash=source_hash,
                candidate_id=analyzed_candidate_id,
            )
            write_analysis_artifacts(self.runs_dir, result)
            append_history(
                self.runs_dir,
                execution_result.run_id,
                EVENT_ANALYSIS_FAILED,
                {"analysis_id": analysis_id, "reason": error},
                revision_number=0,
            )
            return result

        state = compute_candidate_state(
            execution_result, validation_result, judge_assessment
        )
        next_action = seed_recommended_next_action(state)
        context = build_analyzer_context(
            spec=spec,
            candidate_source=source,
            programmer_result=programmer_result,
            designer_result=designer_result,
            execution_result=execution_result,
            electrical=validation_result,
            judge=judge_assessment,
            candidate_state=state,
            measured_validation=measured_validation,
            max_source_chars=self.max_source_chars,
        )
        prompt = build_analyzer_prompt(context)
        p_hash = prompt_hash(prompt)
        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_ANALYZER_PROMPT_BUILT,
            {
                "analysis_id": analysis_id,
                "prompt_hash": p_hash,
                "prompt_version": PROMPT_VERSION,
                "candidate_state": state,
            },
            revision_number=0,
        )

        try:
            llm_response = self.llm.analyze(prompt)
        except Exception as exc:  # noqa: BLE001
            result = self._error_result(
                analysis_id=analysis_id,
                digest=digest,
                programmer_result=programmer_result,
                execution_result=execution_result,
                validation_result=validation_result,
                judge_assessment=judge_assessment,
                reason=f"LLM failure: {exc}",
                created_at=now,
                source_hash=source_hash,
                prompt_hash_value=p_hash,
                evidence=context.evidence_summary,
                state=state,
                next_action=next_action,
                candidate_id=analyzed_candidate_id,
            )
            write_analysis_artifacts(self.runs_dir, result, prompt=prompt)
            append_history(
                self.runs_dir,
                execution_result.run_id,
                EVENT_ANALYSIS_FAILED,
                {"analysis_id": analysis_id, "reason": str(exc)},
                revision_number=0,
            )
            return result

        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_ANALYZER_LLM_COMPLETED,
            {"analysis_id": analysis_id},
            revision_number=0,
        )

        actions, cheat_warnings = filter_prohibited_actions(
            list(llm_response.improvement_actions)
        )
        root_causes = list(llm_response.root_causes)
        post_warnings = list(cheat_warnings)
        post_warnings.extend(_validate_links(root_causes, actions))

        if state == "valid":
            if actions:
                post_warnings.append(
                    "candidate_state=valid; stripped invented improvement_actions"
                )
            actions = []
            next_action = "no_change_needed"
        elif state == "valid_with_improvements":
            next_action = "improve_candidate"
        else:
            next_action = "repair_candidate"

        # Ensure high/critical root causes have evidence (warn only).
        for rc in root_causes:
            if rc.severity in {"high", "critical"} and not rc.evidence:
                post_warnings.append(f"root cause {rc.id} lacks evidence")

        result = AnalysisResult(
            run_id=execution_result.run_id,
            analysis_id=analysis_id,
            status="completed",
            candidate_id=analyzed_candidate_id,
            spec_hash=digest,
            execution_id=execution_result.execution_id,
            validation_id=validation_result.validation_id,
            judge_id=judge_assessment.judge_id,
            candidate_state=state,
            root_causes=root_causes,
            improvement_actions=actions,
            constraints_to_preserve=list(llm_response.constraints_to_preserve),
            do_not_change=list(llm_response.do_not_change),
            evidence_summary=context.evidence_summary,
            recommended_next_action=next_action,
            model_provider=self.provider,
            model_name=self.model_name,
            prompt_version=PROMPT_VERSION,
            prompt_hash=p_hash,
            candidate_source_hash=source_hash,
            created_at=now,
            post_process_warnings=post_warnings,
            explanation=llm_response.explanation,
            context_metadata=dict(context.metadata),
        )
        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_ANALYSIS_VALIDATED,
            {
                "analysis_id": analysis_id,
                "candidate_state": state,
                "recommended_next_action": next_action,
                "action_count": len(actions),
            },
            revision_number=0,
        )
        write_analysis_artifacts(
            self.runs_dir,
            result,
            prompt=prompt,
            response_json=llm_response.model_dump_json(indent=2),
        )
        return result

    def _error_result(
        self,
        *,
        analysis_id: str,
        digest: str,
        programmer_result: ProgrammerResult,
        execution_result: ExecutionResult,
        validation_result: ElectricalValidationResult,
        judge_assessment: JudgeAssessment,
        reason: str,
        created_at: str,
        source_hash: str | None,
        prompt_hash_value: str | None = None,
        evidence: EvidenceSummary | None = None,
        state=None,
        next_action=None,
        candidate_id: str | None = None,
    ) -> AnalysisResult:
        cand_state = state or compute_candidate_state(
            execution_result, validation_result, judge_assessment
        )
        action = next_action or seed_recommended_next_action(cand_state)
        summary = evidence or EvidenceSummary(
            execution_status=execution_result.status,
            tests_passed=execution_result.tests_passed,
            tests_failed=execution_result.tests_failed,
            electrical_passed=bool(validation_result.passed),
            electrical_score=validation_result.score,
            blocking_violation_codes=[
                v.code for v in validation_result.blocking_violations
            ],
            judge_verdict=judge_assessment.verdict,
            judge_status=judge_assessment.status,
        )
        return AnalysisResult(
            run_id=execution_result.run_id,
            analysis_id=analysis_id,
            status="analysis_error",
            candidate_id=candidate_id or programmer_result.generation_id,
            spec_hash=digest,
            execution_id=execution_result.execution_id,
            validation_id=validation_result.validation_id,
            judge_id=judge_assessment.judge_id,
            candidate_state=cand_state,
            evidence_summary=summary,
            recommended_next_action=action,
            model_provider=self.provider,
            model_name=self.model_name,
            prompt_version=PROMPT_VERSION,
            prompt_hash=prompt_hash_value,
            candidate_source_hash=source_hash,
            created_at=created_at,
            error_reason=reason,
        )


def _validate_links(
    root_causes: list[RootCause],
    actions: list[ImprovementAction],
) -> list[str]:
    warnings: list[str] = []
    rc_ids = {rc.id for rc in root_causes}
    for action in actions:
        for ref in action.addresses_root_causes:
            if ref not in rc_ids:
                warnings.append(
                    f"action {action.id} references unknown root cause {ref}"
                )
    return warnings


def _precondition_error(
    spec: DataCenterSpec,
    programmer: ProgrammerResult,
    designer: DesignerResult,
    execution: ExecutionResult,
    electrical: ElectricalValidationResult,
    judge: JudgeAssessment,
    digest: str,
    source: str,
) -> str | None:
    if not source.strip():
        return "candidate source is empty"
    if digest != execution.spec_hash:
        return f"spec_hash mismatch: spec={digest} execution={execution.spec_hash}"
    if digest != electrical.spec_hash:
        return f"spec_hash mismatch: spec={digest} electrical={electrical.spec_hash}"
    if digest != designer.spec_hash:
        return f"spec_hash mismatch: spec={digest} designer={designer.spec_hash}"
    if digest != judge.spec_hash:
        return f"spec_hash mismatch: spec={digest} judge={judge.spec_hash}"
    if programmer.generation_id != designer.baseline_generation_id:
        return "baseline_generation_id mismatch: programmer vs designer"
    if programmer.generation_id != execution.baseline_generation_id:
        return "baseline_generation_id mismatch: programmer vs execution"
    if (
        electrical.baseline_generation_id is not None
        and electrical.baseline_generation_id != programmer.generation_id
    ):
        return "baseline_generation_id mismatch: programmer vs electrical"
    if judge.baseline_generation_id != programmer.generation_id:
        return "baseline_generation_id mismatch: programmer vs judge"
    if execution.execution_id != electrical.execution_id:
        return "execution_id mismatch: execution vs electrical"
    if execution.execution_id != judge.execution_id:
        return "execution_id mismatch: execution vs judge"
    if electrical.validation_id != judge.validation_id:
        return "validation_id mismatch: electrical vs judge"
    if designer.design_id != execution.design_id:
        return "design_id mismatch: designer vs execution"
    return None
