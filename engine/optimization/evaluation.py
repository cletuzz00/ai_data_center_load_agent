"""Reusable candidate evaluation: Executor -> Validator -> Objective -> Judge -> Analyzer.

Owns no electrical equations, no prompts, and no repair logic. Every candidate
is measured independently; generation never implies improvement.
"""

from __future__ import annotations

import time
from uuid import uuid4

from agents.analyzer.agent import AnalyzerAgent
from agents.analyzer.candidate_state import compute_candidate_state, seed_recommended_next_action
from agents.analyzer.models import (
    PROMPT_VERSION as ANALYZER_PROMPT_VERSION,
    AnalysisResult,
    EvidenceSummary,
    ImprovementAction,
    RootCause,
)
from agents.designer.models import DesignerResult
from engine.executor.executor import CodeExecutor
from engine.executor.models import ExecutionResult
from agents.judge.agent import JudgeAgent
from agents.judge.hard_gates import build_hard_gate_summary, finalize_verdict, is_hard_failure
from agents.judge.models import ElectricalInterpretation, JudgeAssessment
from engine.measured.models import MeasuredValidationResult
from engine.measured.validator import MeasuredRealismValidator
from engine.objectives.evaluator import ObjectiveEvaluator
from engine.objectives.models import ObjectiveEvaluationResult, ObjectiveSpec
from engine.optimization.hard_gates import (
    build_objective_snapshot,
    evaluation_status,
    hard_gate_passed,
)
from engine.optimization.models import CandidateEvaluation, JudgePolicy
from pathlib import Path

from agents.pcoder.hashing import sha256_text
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.validation.models import ElectricalValidationResult
from engine.validation.validator import ElectricalValidator

SYNTHETIC_JUDGE_PROVIDER = "deterministic"
SYNTHETIC_JUDGE_MODEL = "hard-gates-only"
SYNTHETIC_ANALYZER_PROVIDER = "deterministic"
SYNTHETIC_ANALYZER_MODEL = "hard-gates-fallback"


class CandidateEvaluator:
    """Runs the deterministic-then-advisory evaluation sequence for one candidate."""

    def __init__(
        self,
        *,
        executor: CodeExecutor,
        validator: ElectricalValidator,
        judge: JudgeAgent,
        analyzer: AnalyzerAgent,
        objective_evaluator: ObjectiveEvaluator | None = None,
        measured_validator: MeasuredRealismValidator | None = None,
        measured_library: object | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
    ) -> None:
        self.executor = executor
        self.validator = validator
        self.judge = judge
        self.analyzer = analyzer
        self.objective_evaluator = objective_evaluator or ObjectiveEvaluator()
        # Prefer always-on MeasuredLibrary; fall back to single-dataset validator.
        self.measured_library = measured_library
        self.measured_validator = measured_validator
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex

    def evaluate(
        self,
        *,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        candidate_id: str,
        candidate_source: str,
        iteration: int,
        source_candidate_id: str | None = None,
        analysis_source_candidate_id: str | None = None,
        generation_id: str | None = None,
        run_judge: bool = True,
        judge_policy: JudgePolicy | None = None,
        objective: ObjectiveSpec | None = None,
        candidate_record=None,
    ) -> CandidateEvaluation:
        started = time.monotonic()
        warnings: list[str] = []
        evaluation_id = f"evaluation_{uuid4().hex[:12]}"
        policy: JudgePolicy = judge_policy or ("always" if run_judge else "disabled")

        execution = self._execute(
            spec, baseline, designer_result, candidate_id, candidate_source
        )
        electrical = self._validate(spec, execution, warnings)
        measured = self._validate_measured(spec, execution, warnings)
        gate_ok = hard_gate_passed(execution, electrical, measured)
        objective_evaluation = self._evaluate_objective(
            spec=spec,
            objective=objective,
            candidate_id=candidate_id,
            execution=execution,
            electrical=electrical,
            warnings=warnings,
        )
        should_run_judge = _should_run_judge(policy, gate_ok)
        judge_assessment = self._judge(
            spec,
            baseline,
            designer_result,
            execution,
            electrical,
            run_judge=should_run_judge,
            warnings=warnings,
        )
        analysis = self._analyze(
            spec,
            baseline,
            designer_result,
            execution,
            electrical,
            judge_assessment,
            candidate_id=candidate_id,
            candidate_source=candidate_source,
            warnings=warnings,
            measured=measured,
        )

        runtime = time.monotonic() - started
        profile_hash = _profile_hash(execution)
        return CandidateEvaluation(
            candidate_id=candidate_id,
            candidate_hash=sha256_text(candidate_source),
            source_candidate_id=source_candidate_id,
            analysis_source_candidate_id=analysis_source_candidate_id,
            iteration=iteration,
            evaluation_id=evaluation_id,
            generation_id=generation_id,
            execution_result=execution,
            electrical_validation=electrical,
            measured_validation=measured,
            objective_evaluation=objective_evaluation,
            judge_assessment=judge_assessment,
            analysis_result=analysis,
            candidate_record=candidate_record,
            profile_hash=profile_hash,
            hard_gate_passed=gate_ok,
            evaluation_status=evaluation_status(
                execution,
                electrical,
                judge_assessment,
                analysis,
                judge_requested=should_run_judge,
            ),
            objective=build_objective_snapshot(
                execution,
                electrical,
                judge_assessment,
                analysis,
                evaluation_runtime_seconds=runtime,
                objective_evaluation=objective_evaluation,
            ),
            warnings=warnings,
            created_at=utc_now(),
        )

    def _execute(
        self,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        candidate_id: str,
        candidate_source: str,
    ) -> ExecutionResult:
        return self.executor.execute(
            spec,
            baseline,
            designer_result,
            candidate_source=candidate_source,
            candidate_id=candidate_id,
        )

    def _validate(
        self,
        spec: DataCenterSpec,
        execution: ExecutionResult,
        warnings: list[str],
    ) -> ElectricalValidationResult | None:
        try:
            return self.validator.validate(spec, execution)
        except Exception as exc:  # noqa: BLE001 - never lose deterministic results
            warnings.append(f"electrical validation raised: {exc}")
            return None

    def _validate_measured(
        self,
        spec: DataCenterSpec,
        execution: ExecutionResult,
        warnings: list[str],
    ) -> MeasuredValidationResult | None:
        scorer = self.measured_library or self.measured_validator
        if scorer is None:
            return None
        if not execution.load_profile_path:
            warnings.append("measured validation skipped: missing load_profile_path")
            return None
        try:
            return scorer.validate(
                execution.load_profile_path,
                spec=spec,
                candidate_label=execution.load_profile_path,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"measured validation raised: {exc}")
            return None

    def _evaluate_objective(
        self,
        *,
        spec: DataCenterSpec,
        objective: ObjectiveSpec | None,
        candidate_id: str,
        execution: ExecutionResult,
        electrical: ElectricalValidationResult | None,
        warnings: list[str],
    ) -> ObjectiveEvaluationResult | None:
        try:
            return self.objective_evaluator.evaluate(
                run_id=self.run_id,
                candidate_id=candidate_id,
                spec=spec,
                objective=objective,
                electrical=electrical,
                load_profile_path=execution.load_profile_path,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"objective evaluation raised: {exc}")
            return None

    def _judge(
        self,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        execution: ExecutionResult,
        electrical: ElectricalValidationResult | None,
        *,
        run_judge: bool,
        warnings: list[str],
    ) -> JudgeAssessment | None:
        if electrical is None:
            warnings.append("judge skipped: no electrical validation result")
            return None
        if not run_judge:
            return synthetic_judge_assessment(execution, electrical)
        try:
            return self.judge.evaluate(
                spec,
                baseline,
                designer_result,
                execution,
                electrical,
            )
        except Exception as exc:  # noqa: BLE001 - judge is advisory only
            warnings.append(f"judge raised: {exc}")
            return None

    def _analyze(
        self,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        execution: ExecutionResult,
        electrical: ElectricalValidationResult | None,
        judge_assessment: JudgeAssessment | None,
        *,
        candidate_id: str,
        candidate_source: str,
        warnings: list[str],
        measured: MeasuredValidationResult | None = None,
    ) -> AnalysisResult | None:
        if electrical is None:
            warnings.append("analyzer skipped: no electrical validation result")
            return None
        assessment = judge_assessment
        if assessment is None:
            assessment = synthetic_judge_assessment(execution, electrical)
            warnings.append("analyzer used deterministic hard-gate assessment")
        analysis: AnalysisResult | None = None
        try:
            analysis = self.analyzer.analyze(
                spec,
                baseline,
                designer_result,
                execution,
                electrical,
                assessment,
                candidate_source=candidate_source,
                candidate_id=candidate_id,
                measured_validation=measured,
            )
        except TypeError:
            # Older analyzer signature without measured_validation.
            try:
                analysis = self.analyzer.analyze(
                    spec,
                    baseline,
                    designer_result,
                    execution,
                    electrical,
                    assessment,
                    candidate_source=candidate_source,
                    candidate_id=candidate_id,
                )
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"analyzer raised: {exc}")
                analysis = None
        except Exception as exc:  # noqa: BLE001 - fall back so PCoder can continue
            warnings.append(f"analyzer raised: {exc}")
            analysis = None

        if analysis is not None and analysis.status == "completed":
            return analysis

        reason = (
            analysis.error_reason
            if analysis is not None and analysis.error_reason
            else "analyzer unavailable or returned non-completed status"
        )
        warnings.append("analyzer used deterministic fallback")
        return synthetic_analysis_result(
            execution=execution,
            electrical=electrical,
            judge_assessment=assessment,
            candidate_id=candidate_id,
            candidate_source=candidate_source,
            reason=reason,
            measured=measured,
        )


def _should_run_judge(policy: JudgePolicy, hard_gate_ok: bool) -> bool:
    if policy == "disabled":
        return False
    if policy == "always":
        return True
    return hard_gate_ok


def _profile_hash(execution: ExecutionResult) -> str | None:
    path = execution.load_profile_path
    if not path:
        return None
    file_path = Path(path)
    if not file_path.is_file():
        return None
    return sha256_text(file_path.read_text(encoding="utf-8"))


def synthetic_analysis_result(
    *,
    execution: ExecutionResult,
    electrical: ElectricalValidationResult,
    judge_assessment: JudgeAssessment,
    candidate_id: str,
    candidate_source: str,
    reason: str,
    measured: MeasuredValidationResult | None = None,
) -> AnalysisResult:
    """Completed deterministic analysis so optimization can continue without LLM Analyzer."""
    state = compute_candidate_state(execution, electrical, judge_assessment)
    next_action = seed_recommended_next_action(state)
    codes = [v.code for v in electrical.blocking_violations]
    root_causes: list[RootCause] = []
    actions: list[ImprovementAction] = []
    if (
        measured is not None
        and measured.blocking
        and not measured.passed
        and not measured.reference_only
    ):
        root_causes.append(
            RootCause(
                id="RC_MEASURED",
                category="other",
                severity="high",
                description=f"Measured realism failed: {measured.message}",
                evidence=[
                    f"realism_distance="
                    f"{None if measured.realism_score is None else measured.realism_score.realism_distance}",
                    f"scale_ratio={measured.scale_ratio}",
                ],
                related_violation_codes=[measured.code],
            )
        )
        for index, hint in enumerate(measured.repair_hints[:5], start=1):
            actions.append(
                ImprovementAction(
                    id=f"IA_MEASURED_{index}",
                    priority=index,
                    category="other",
                    description=hint,
                    rationale="Measured holdout realism gate failed",
                    addresses_root_causes=["RC_MEASURED"],
                    expected_effect="MeasuredValidationResult.passed becomes true",
                    risk="medium",
                    verification=["measured realism passes"],
                )
            )
        if next_action == "no_change_needed":
            next_action = "improve_candidate"
    elif measured is not None and measured.soft_guide and measured.repair_hints:
        root_causes.append(
            RootCause(
                id="RC_MEASURED_SOFT",
                category="other",
                severity="medium",
                description=(
                    f"Measured library soft guide: best peer="
                    f"{measured.best_peer_id}, distance="
                    f"{measured.measured_best_distance}"
                ),
                evidence=[
                    f"peers={[p.dataset_id for p in measured.peers if p.selected]}",
                    measured.message,
                ],
                related_violation_codes=[],
            )
        )
        for index, hint in enumerate(measured.repair_hints[:5], start=1):
            actions.append(
                ImprovementAction(
                    id=f"IA_MEASURED_SOFT_{index}",
                    priority=index,
                    category="other",
                    description=hint,
                    rationale="Measured library soft guide (non-blocking)",
                    addresses_root_causes=["RC_MEASURED_SOFT"],
                    expected_effect="Lower measured peer distance while keeping Layer-1 pass",
                    risk="low",
                    verification=["measured peer distance improves"],
                )
            )
        # Soft guide must not force repair; variant/selection policies decide next steps.
    if execution.status == "tests_failed":
        root_causes.append(
            RootCause(
                id="RC_TESTS",
                category="testing",
                severity="high",
                description="Designer/pytest suite failed for this candidate",
                evidence=[f"execution.status={execution.status}"],
                related_test_failures=[
                    f"tests_failed={execution.tests_failed}",
                ],
            )
        )
        actions.append(
            ImprovementAction(
                id="IA_TESTS",
                priority=1,
                category="testing",
                description="Repair code so the Layer-1 pytest suite passes",
                rationale="Hard gates require tests to pass",
                addresses_root_causes=["RC_TESTS"],
                expected_effect="execution.status becomes success",
                risk="medium",
                verification=["pytest suite passes"],
            )
        )
    if execution.status in {"program_failed", "timeout", "executor_error"} or (
        execution.load_profile_path is None
        and execution.status != "tests_failed"
    ):
        root_causes.append(
            RootCause(
                id="RC_EXEC",
                category="runtime",
                severity="critical",
                description="Candidate failed to execute or produce a load profile",
                evidence=[f"execution.status={execution.status}"],
            )
        )
        actions.append(
            ImprovementAction(
                id="IA_EXEC",
                priority=1,
                category="runtime",
                description="Fix runtime/entrypoint so generate_load_profile writes a valid profile",
                rationale="Hard gates require a successful execution artifact",
                addresses_root_causes=["RC_EXEC"],
                expected_effect="load_profile.csv is produced",
                risk="medium",
                verification=["execution.status success", "load_profile present"],
            )
        )
    for index, code in enumerate(codes, start=1):
        rc_id = f"RC_ELEC_{index}"
        root_causes.append(
            RootCause(
                id=rc_id,
                category="capacity" if "CAPACITY" in code else "other",
                severity="critical",
                description=f"Electrical blocking violation: {code}",
                evidence=[f"ElectricalValidationResult:{code}"],
                related_violation_codes=[code],
            )
        )
        actions.append(
            ImprovementAction(
                id=f"IA_ELEC_{index}",
                priority=index,
                category="capacity" if "CAPACITY" in code else "other",
                description=(
                    "Adjust workload generation so facility demand stays within "
                    f"site limits while preserving GPU/node/PUE equations ({code})"
                ),
                rationale=f"Blocking electrical check failed: {code}",
                addresses_root_causes=[rc_id],
                expected_effect=f"{code} no longer blocking",
                risk="medium",
                verification=[f"{code} cleared"],
            )
        )
    if not root_causes and next_action != "no_change_needed":
        root_causes.append(
            RootCause(
                id="RC_GENERIC",
                category="other",
                severity="medium",
                description="Candidate needs repair; analyzer LLM unavailable",
                evidence=[reason],
            )
        )
        actions.append(
            ImprovementAction(
                id="IA_GENERIC",
                priority=1,
                category="other",
                description="Improve candidate toward hard-gate compliance",
                rationale=reason,
                addresses_root_causes=["RC_GENERIC"],
                expected_effect="candidate passes execution, tests, and electrical gates",
                risk="medium",
                verification=["hard gates pass"],
            )
        )
    return AnalysisResult(
        run_id=execution.run_id,
        analysis_id=f"analysis_{uuid4().hex[:12]}",
        status="completed",
        candidate_id=candidate_id,
        spec_hash=execution.spec_hash,
        execution_id=execution.execution_id,
        validation_id=electrical.validation_id,
        judge_id=judge_assessment.judge_id,
        candidate_state=state,
        root_causes=root_causes,
        improvement_actions=actions,
        evidence_summary=EvidenceSummary(
            execution_status=execution.status,
            tests_passed=execution.tests_passed,
            tests_failed=execution.tests_failed,
            electrical_passed=bool(electrical.passed),
            electrical_score=electrical.score,
            blocking_violation_codes=codes,
            judge_verdict=judge_assessment.verdict,
            judge_status=judge_assessment.status,
        ),
        recommended_next_action=next_action,
        model_provider=SYNTHETIC_ANALYZER_PROVIDER,
        model_name=SYNTHETIC_ANALYZER_MODEL,
        prompt_version=ANALYZER_PROMPT_VERSION,
        candidate_source_hash=sha256_text(candidate_source),
        created_at=utc_now(),
        post_process_warnings=[f"deterministic analyzer fallback: {reason}"],
        explanation=(
            "Deterministic analyzer fallback built from Executor + electrical "
            f"validation evidence ({reason})."
        ),
    )


def synthetic_judge_assessment(
    execution: ExecutionResult,
    electrical: ElectricalValidationResult,
) -> JudgeAssessment:
    """Deterministic stand-in when the LLM judge is disabled or unavailable."""
    gates = build_hard_gate_summary(execution, electrical)
    hard_failure = is_hard_failure(gates)
    verdict, _ = finalize_verdict(
        "invalid_due_to_hard_failure" if hard_failure else "acceptable",
        hard_failure=hard_failure,
    )
    return JudgeAssessment(
        run_id=execution.run_id,
        judge_id=f"judge_{uuid4().hex[:12]}",
        status="completed",
        spec_hash=execution.spec_hash,
        baseline_generation_id=execution.baseline_generation_id,
        design_id=execution.design_id,
        execution_id=execution.execution_id,
        validation_id=electrical.validation_id,
        verdict=verdict,
        hard_gate_summary=gates,
        electrical_interpretation=ElectricalInterpretation(
            deterministic_validation_passed=bool(electrical.passed),
            important_violations=[v.code for v in electrical.blocking_violations],
        ),
        confidence=1.0,
        model_provider=SYNTHETIC_JUDGE_PROVIDER,
        model_name=SYNTHETIC_JUDGE_MODEL,
        created_at=utc_now(),
        post_process_warnings=["judge disabled; verdict derived from hard gates only"],
    )
