"""JudgeAgent: advisory qualitative critique after deterministic validation.

Does not override ExecutionResult or ElectricalValidationResult.
Does not modify baseline.py, tests, or load_profile.csv.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from agents.designer.models import DesignerResult
from engine.executor.models import ExecutionResult
from agents.judge.context_builder import build_judge_context
from agents.judge.hard_gates import (
    build_hard_gate_summary,
    clamp_confidence,
    finalize_verdict,
    is_hard_failure,
)
from agents.judge.models import (
    PROMPT_VERSION,
    ElectricalInterpretation,
    JudgeAssessment,
    JudgeLLMResponse,
    RequirementCoverageAssessment,
)
from agents.judge.prompt_builder import build_judge_prompt, prompt_hash
from agents.judge.provider import JudgeLLM, load_judge_model_config
from agents.judge.storage import (
    EVENT_JUDGE_FAILED,
    EVENT_JUDGE_HARD_GATES_APPLIED,
    EVENT_JUDGE_LLM_COMPLETED,
    EVENT_JUDGE_PROMPT_BUILT,
    EVENT_JUDGE_STARTED,
    write_judge_artifacts,
)
from shared.llm.factory import build_judge_llm
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import append_history, utc_now
from engine.validation.models import ElectricalValidationResult
from engine.validation.provenance import file_sha256, resolve_baseline_path


class JudgeAgent:
    """Advisory judge. Hard gates are enforced in trusted Python."""

    def __init__(
        self,
        llm: JudgeLLM | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        model_name: str | None = None,
        provider: str | None = None,
        models_config_path: Path | str | None = None,
        max_source_chars: int = 40_000,
    ) -> None:
        cfg = load_judge_model_config(models_config_path)
        self.llm = llm or build_judge_llm(models_config_path)
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.provider = provider or cfg.provider
        self.model_name = model_name or cfg.model
        self.max_source_chars = max_source_chars

    def evaluate(
        self,
        spec: DataCenterSpec,
        programmer_result: ProgrammerResult,
        designer_result: DesignerResult,
        execution_result: ExecutionResult,
        electrical_validation_result: ElectricalValidationResult,
    ) -> JudgeAssessment:
        judge_id = f"judge_{uuid4().hex[:12]}"
        now = utc_now()
        digest = spec_hash(spec)

        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_JUDGE_STARTED,
            {
                "judge_id": judge_id,
                "execution_id": execution_result.execution_id,
                "validation_id": electrical_validation_result.validation_id,
            },
            revision_number=0,
        )

        error = _precondition_error(
            spec,
            programmer_result,
            designer_result,
            execution_result,
            electrical_validation_result,
            digest,
        )
        if error is not None:
            assessment = self._error_assessment(
                judge_id=judge_id,
                spec_hash_value=digest,
                programmer_result=programmer_result,
                designer_result=designer_result,
                execution_result=execution_result,
                electrical=electrical_validation_result,
                reason=error,
                created_at=now,
            )
            write_judge_artifacts(self.runs_dir, assessment)
            append_history(
                self.runs_dir,
                execution_result.run_id,
                EVENT_JUDGE_FAILED,
                {"judge_id": judge_id, "reason": error},
                revision_number=0,
            )
            return assessment

        hard_gates = build_hard_gate_summary(
            execution_result, electrical_validation_result
        )
        context = build_judge_context(
            spec=spec,
            programmer_result=programmer_result,
            designer_result=designer_result,
            execution_result=execution_result,
            electrical=electrical_validation_result,
            hard_gates=hard_gates,
            max_source_chars=self.max_source_chars,
            runs_dir=self.runs_dir,
        )
        prompt = build_judge_prompt(context)
        p_hash = prompt_hash(prompt)
        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_JUDGE_PROMPT_BUILT,
            {
                "judge_id": judge_id,
                "prompt_hash": p_hash,
                "prompt_version": PROMPT_VERSION,
                "source_truncated": context.source_truncated,
            },
            revision_number=0,
        )

        try:
            llm_response = self.llm.evaluate_candidate(prompt)
        except Exception as exc:  # noqa: BLE001 — isolate LLM failures
            assessment = self._error_assessment(
                judge_id=judge_id,
                spec_hash_value=digest,
                programmer_result=programmer_result,
                designer_result=designer_result,
                execution_result=execution_result,
                electrical=electrical_validation_result,
                reason=f"LLM failure: {exc}",
                created_at=now,
                prompt_hash_value=p_hash,
                hard_gates=hard_gates,
            )
            write_judge_artifacts(self.runs_dir, assessment, prompt=prompt)
            append_history(
                self.runs_dir,
                execution_result.run_id,
                EVENT_JUDGE_FAILED,
                {"judge_id": judge_id, "reason": str(exc)},
                revision_number=0,
            )
            return assessment

        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_JUDGE_LLM_COMPLETED,
            {"judge_id": judge_id},
            revision_number=0,
        )

        confidence, conf_warnings = clamp_confidence(llm_response.confidence)
        hard_fail = is_hard_failure(hard_gates)
        verdict, verdict_warnings = finalize_verdict(
            llm_response.proposed_verdict, hard_failure=hard_fail
        )
        post_warnings = conf_warnings + verdict_warnings

        electrical_interp = ElectricalInterpretation(
            deterministic_validation_passed=bool(electrical_validation_result.passed),
            important_violations=[
                v.code for v in electrical_validation_result.blocking_violations
            ],
            important_warnings=[v.code for v in electrical_validation_result.warnings],
            engineering_comments=list(llm_response.electrical_comments),
        )

        baseline_path = resolve_baseline_path(execution_result.load_profile_path)
        baseline_digest = file_sha256(baseline_path) if baseline_path else None

        assessment = JudgeAssessment(
            run_id=execution_result.run_id,
            judge_id=judge_id,
            status="completed",
            spec_hash=digest,
            baseline_generation_id=programmer_result.generation_id,
            design_id=designer_result.design_id,
            execution_id=execution_result.execution_id,
            validation_id=electrical_validation_result.validation_id,
            verdict=verdict,
            hard_gate_summary=hard_gates,
            requirement_coverage=llm_response.requirement_coverage,
            implementation_assessment=llm_response.implementation_assessment,
            test_assessment=llm_response.test_assessment,
            electrical_interpretation=electrical_interp,
            issues=list(llm_response.issues),
            strengths=list(llm_response.strengths),
            recommendations=list(llm_response.recommendations),
            confidence=confidence,
            model_provider=self.provider,
            model_name=self.model_name,
            prompt_version=PROMPT_VERSION,
            prompt_hash=p_hash,
            baseline_hash=baseline_digest,
            created_at=now,
            post_process_warnings=post_warnings,
            source_truncated=context.source_truncated,
            context_metadata=dict(context.metadata),
        )
        append_history(
            self.runs_dir,
            execution_result.run_id,
            EVENT_JUDGE_HARD_GATES_APPLIED,
            {
                "judge_id": judge_id,
                "hard_failure": hard_fail,
                "verdict": verdict,
                "proposed_verdict": llm_response.proposed_verdict,
            },
            revision_number=0,
        )
        write_judge_artifacts(
            self.runs_dir,
            assessment,
            prompt=prompt,
            response_json=llm_response.model_dump_json(indent=2),
        )
        return assessment

    def _error_assessment(
        self,
        *,
        judge_id: str,
        spec_hash_value: str,
        programmer_result: ProgrammerResult,
        designer_result: DesignerResult,
        execution_result: ExecutionResult,
        electrical: ElectricalValidationResult,
        reason: str,
        created_at: str,
        prompt_hash_value: str | None = None,
        hard_gates=None,
    ) -> JudgeAssessment:
        gates = hard_gates or build_hard_gate_summary(execution_result, electrical)
        verdict = (
            "invalid_due_to_hard_failure"
            if is_hard_failure(gates)
            else "needs_improvement"
        )
        return JudgeAssessment(
            run_id=execution_result.run_id,
            judge_id=judge_id,
            status="judge_error",
            spec_hash=spec_hash_value,
            baseline_generation_id=programmer_result.generation_id,
            design_id=designer_result.design_id,
            execution_id=execution_result.execution_id,
            validation_id=electrical.validation_id,
            verdict=verdict,
            hard_gate_summary=gates,
            requirement_coverage=RequirementCoverageAssessment(),
            electrical_interpretation=ElectricalInterpretation(
                deterministic_validation_passed=bool(electrical.passed),
                important_violations=[v.code for v in electrical.blocking_violations],
                important_warnings=[v.code for v in electrical.warnings],
            ),
            confidence=0.0,
            model_provider=self.provider,
            model_name=self.model_name,
            prompt_version=PROMPT_VERSION,
            prompt_hash=prompt_hash_value,
            created_at=created_at,
            error_reason=reason,
        )


def _precondition_error(
    spec: DataCenterSpec,
    programmer: ProgrammerResult,
    designer: DesignerResult,
    execution: ExecutionResult,
    electrical: ElectricalValidationResult,
    digest: str,
) -> str | None:
    if not programmer.source_code.strip():
        return "programmer source_code is empty"
    if digest != execution.spec_hash:
        return f"spec_hash mismatch: spec={digest} execution={execution.spec_hash}"
    if digest != electrical.spec_hash:
        return f"spec_hash mismatch: spec={digest} electrical={electrical.spec_hash}"
    if digest != designer.spec_hash:
        return f"spec_hash mismatch: spec={digest} designer={designer.spec_hash}"
    if programmer.generation_id != designer.baseline_generation_id:
        return "baseline_generation_id mismatch: programmer vs designer"
    if programmer.generation_id != execution.baseline_generation_id:
        return "baseline_generation_id mismatch: programmer vs execution"
    if (
        electrical.baseline_generation_id is not None
        and electrical.baseline_generation_id != programmer.generation_id
    ):
        return "baseline_generation_id mismatch: programmer vs electrical"
    if execution.execution_id != electrical.execution_id:
        return "execution_id mismatch: execution vs electrical"
    if designer.design_id != execution.design_id:
        return "design_id mismatch: designer vs execution"
    if electrical.design_id is not None and electrical.design_id != designer.design_id:
        return "design_id mismatch: designer vs electrical"
    return None
