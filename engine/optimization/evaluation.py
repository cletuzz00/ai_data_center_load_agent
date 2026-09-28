"""Reusable candidate evaluation: Executor -> Validator -> Objective -> Judge -> Analyzer.

Owns no electrical equations, no prompts, and no repair logic. Every candidate
is measured independently; generation never implies improvement.
"""

from __future__ import annotations

import time
from uuid import uuid4

from agents.analyzer.agent import AnalyzerAgent
from agents.analyzer.models import AnalysisResult
from agents.designer.models import DesignerResult
from engine.executor.executor import CodeExecutor
from engine.executor.models import ExecutionResult
from agents.judge.agent import JudgeAgent
from agents.judge.hard_gates import build_hard_gate_summary, finalize_verdict, is_hard_failure
from agents.judge.models import ElectricalInterpretation, JudgeAssessment
from engine.objectives.evaluator import ObjectiveEvaluator
from engine.objectives.models import ObjectiveEvaluationResult, ObjectiveSpec
from engine.optimization.hard_gates import (
    build_objective_snapshot,
    evaluation_status,
    hard_gate_passed,
)
from engine.optimization.models import CandidateEvaluation, JudgePolicy
from agents.pcoder.hashing import sha256_text
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.validation.models import ElectricalValidationResult
from engine.validation.validator import ElectricalValidator

SYNTHETIC_JUDGE_PROVIDER = "deterministic"
SYNTHETIC_JUDGE_MODEL = "hard-gates-only"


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
        runs_dir: str = "runs",
        run_id: str | None = None,
    ) -> None:
        self.executor = executor
        self.validator = validator
        self.judge = judge
        self.analyzer = analyzer
        self.objective_evaluator = objective_evaluator or ObjectiveEvaluator()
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
        gate_ok = hard_gate_passed(execution, electrical)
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
        )

        runtime = time.monotonic() - started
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
            objective_evaluation=objective_evaluation,
            judge_assessment=judge_assessment,
            analysis_result=analysis,
            candidate_record=candidate_record,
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
    ) -> AnalysisResult | None:
        if electrical is None:
            warnings.append("analyzer skipped: no electrical validation result")
            return None
        assessment = judge_assessment
        if assessment is None:
            assessment = synthetic_judge_assessment(execution, electrical)
            warnings.append("analyzer used deterministic hard-gate assessment")
        try:
            return self.analyzer.analyze(
                spec,
                baseline,
                designer_result,
                execution,
                electrical,
                assessment,
                candidate_source=candidate_source,
                candidate_id=candidate_id,
            )
        except Exception as exc:  # noqa: BLE001 - PCoder must not see bad analysis
            warnings.append(f"analyzer raised: {exc}")
            return None


def _should_run_judge(policy: JudgePolicy, hard_gate_ok: bool) -> bool:
    if policy == "disabled":
        return False
    if policy == "always":
        return True
    return hard_gate_ok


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
