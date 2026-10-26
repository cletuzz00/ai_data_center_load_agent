"""OptimizationOrchestrator: bounded candidate generation and evaluation loop.

Coordinates existing components only. Contains no electrical equations, no LLM
prompts, no repair logic, no validation logic, and no candidate selection.
Generating a candidate never implies improvement; every candidate is re-evaluated.
"""

from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

from agents.analyzer.agent import AnalyzerAgent
from agents.analyzer.provider import AnalyzerLLM
from agents.designer.models import DesignerResult
from engine.executor.executor import CodeExecutor
from agents.judge.agent import JudgeAgent
from agents.judge.provider import JudgeLLM
from engine.optimization.config import load_optimization_config
from engine.optimization.evaluation import CandidateEvaluator
from engine.optimization.history import (
    EVENT_BASELINE_EVALUATED,
    EVENT_CANDIDATE_EVALUATED,
    EVENT_CANDIDATE_EVALUATION_STARTED,
    EVENT_CANDIDATE_GENERATED,
    EVENT_CANDIDATE_GENERATION_STARTED,
    EVENT_CANDIDATE_REPEATED,
    EVENT_ITERATION_COMPLETED,
    EVENT_ITERATION_STARTED,
    EVENT_OPTIMIZATION_COMPLETED,
    EVENT_OPTIMIZATION_FAILED,
    EVENT_OPTIMIZATION_STARTED,
    EVENT_STOP_CONDITION_MET,
    OptimizationHistory,
    next_optimization_id,
    write_optimization_config,
    write_optimization_result,
)
from engine.optimization.models import (
    BASELINE_CANDIDATE_ID,
    CandidateEvaluation,
    CandidateGenerationRecord,
    OptimizationConfig,
    OptimizationResult,
    StopReason,
)
from engine.optimization.stopping import (
    final_status,
    stop_after_failure,
    stop_before_iteration,
    stop_on_repeat,
)
from agents.pcoder.agent import PCoderAgent
from agents.pcoder.provider import PCoderLLM
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from engine.objectives.models import ObjectiveSpec
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from engine.validation.validator import ElectricalValidator


class OptimizationOrchestrator:
    """Sequential loop owner. Parallel evaluation is intentionally not implemented."""

    def __init__(
        self,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        models_config_path: Path | str | None = None,
        optimization_config_path: Path | str | None = None,
        executor: CodeExecutor | None = None,
        validator: ElectricalValidator | None = None,
        judge: JudgeAgent | None = None,
        analyzer: AnalyzerAgent | None = None,
        pcoder: PCoderAgent | None = None,
        judge_llm: JudgeLLM | None = None,
        analyzer_llm: AnalyzerLLM | None = None,
        pcoder_llm: PCoderLLM | None = None,
        evaluator: CandidateEvaluator | None = None,
    ) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.optimization_config_path = optimization_config_path
        self.objective: ObjectiveSpec | None = None
        self.executor = executor or CodeExecutor(runs_dir=runs_dir, run_id=self.run_id)
        self.validator = validator or ElectricalValidator(runs_dir=runs_dir)
        self.judge = judge or JudgeAgent(
            llm=judge_llm,
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.analyzer = analyzer or AnalyzerAgent(
            llm=analyzer_llm,
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.pcoder = pcoder or PCoderAgent(
            llm=pcoder_llm,
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.evaluator = evaluator or CandidateEvaluator(
            executor=self.executor,
            validator=self.validator,
            judge=self.judge,
            analyzer=self.analyzer,
            runs_dir=runs_dir,
            run_id=self.run_id,
        )
        self.measured_validator = None  # set via set_measured_validator()

    def set_measured_validator(self, validator) -> None:
        """Optional MeasuredRealismValidator used during candidate evaluation."""
        self.measured_validator = validator
        if hasattr(self.evaluator, "measured_validator"):
            self.evaluator.measured_validator = validator

    def run(
        self,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        config: OptimizationConfig | None = None,
        objective: ObjectiveSpec | None = None,
    ) -> OptimizationResult:
        self.objective = objective
        cfg = config or load_optimization_config(self.optimization_config_path)
        started = time.monotonic()
        started_at = utc_now()
        digest = spec_hash(spec)
        optimization_id = next_optimization_id(self.runs_dir, self.run_id)
        history = OptimizationHistory(self.runs_dir, self.run_id, optimization_id)
        write_optimization_config(self.runs_dir, self.run_id, optimization_id, cfg)
        history.append(
            EVENT_OPTIMIZATION_STARTED,
            {
                "strategy": cfg.strategy,
                "max_iterations": cfg.max_iterations,
                "spec_hash": digest,
                "baseline_generation_id": baseline.generation_id,
                "design_id": designer_result.design_id,
            },
        )

        state = _LoopState(baseline_source=baseline.source_code)

        provenance_error = _provenance_error(spec, baseline, designer_result, digest)
        if provenance_error is not None:
            history.append(
                EVENT_OPTIMIZATION_FAILED,
                {"reason": provenance_error, "stop_reason": "PROVENANCE_ERROR"},
            )
            return self._result(
                optimization_id=optimization_id,
                cfg=cfg,
                digest=digest,
                baseline=baseline,
                designer_result=designer_result,
                state=state,
                stop_reason="PROVENANCE_ERROR",
                started_at=started_at,
                runtime=time.monotonic() - started,
                error_reason=provenance_error,
            )

        if not cfg.evaluate_baseline:
            # Without a measured baseline there is no analysis to drive PCoder.
            history.append(
                EVENT_STOP_CONDITION_MET,
                {"stop_reason": "MANUAL_POLICY_STOP", "reason": "evaluate_baseline=false"},
            )
            return self._finish(
                optimization_id=optimization_id,
                cfg=cfg,
                digest=digest,
                baseline=baseline,
                designer_result=designer_result,
                state=state,
                stop_reason="MANUAL_POLICY_STOP",
                started_at=started_at,
                runtime=time.monotonic() - started,
                history=history,
            )

        baseline_evaluation = self._evaluate(
            spec=spec,
            baseline=baseline,
            designer_result=designer_result,
            candidate_id=BASELINE_CANDIDATE_ID,
            candidate_source=state.baseline_source,
            iteration=0,
            cfg=cfg,
            history=history,
            source_candidate_id=None,
            analysis_source_candidate_id=None,
            generation_id=None,
        )
        state.record_evaluation(
            baseline_evaluation,
            lineage_source=None,
            source=state.baseline_source,
        )
        history.append(
            EVENT_BASELINE_EVALUATED,
            _evaluation_payload(baseline_evaluation),
        )

        stop_reason = self._loop(
            spec=spec,
            baseline=baseline,
            designer_result=designer_result,
            cfg=cfg,
            state=state,
            history=history,
        )

        return self._finish(
            optimization_id=optimization_id,
            cfg=cfg,
            digest=digest,
            baseline=baseline,
            designer_result=designer_result,
            state=state,
            stop_reason=stop_reason,
            started_at=started_at,
            runtime=time.monotonic() - started,
            history=history,
        )

    def _loop(
        self,
        *,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        cfg: OptimizationConfig,
        state: _LoopState,
        history: OptimizationHistory,
    ) -> StopReason:
        for iteration in range(1, cfg.max_iterations + 1):
            previous = state.latest_evaluation
            reason = stop_before_iteration(
                previous,
                cfg,
                consecutive_failures=state.consecutive_failures,
            )
            if reason is not None:
                history.append(
                    EVENT_STOP_CONDITION_MET,
                    {"stop_reason": reason, "iteration": iteration},
                )
                return reason
            assert previous is not None and previous.analysis_result is not None

            history.append(EVENT_ITERATION_STARTED, {"iteration": iteration})
            code_source_id, code_source, source_strategy = state.resolve_code_source(cfg)
            analysis = previous.analysis_result
            analysis_source_id = previous.candidate_id

            history.append(
                EVENT_CANDIDATE_GENERATION_STARTED,
                {
                    "iteration": iteration,
                    "code_source_candidate_id": code_source_id,
                    "analysis_source_candidate_id": analysis_source_id,
                    "source_strategy": source_strategy,
                    "analysis_id": analysis.analysis_id,
                },
            )
            pcoder_result = self.pcoder.generate_improved_code(
                spec,
                code_source,
                analysis,
                source_candidate_id=code_source_id,
                source_strategy=source_strategy,
                programmer_generation_id=(
                    baseline.generation_id
                    if code_source_id == BASELINE_CANDIDATE_ID
                    else None
                ),
                analysis_source_candidate_id=analysis_source_id,
                force_mutation=self.pcoder.force_mutation,
            )
            record = CandidateGenerationRecord(
                iteration=iteration,
                candidate_id=(
                    pcoder_result.candidate_id
                    if pcoder_result.status == "generated"
                    else None
                ),
                generation_id=pcoder_result.generation_id,
                status=pcoder_result.status,
                code_source_candidate_id=code_source_id,
                analysis_source_candidate_id=analysis_source_id,
                source_strategy=source_strategy,
                candidate_hash=pcoder_result.candidate_hash,
                analysis_id=pcoder_result.analysis_id,
                error_reason=pcoder_result.error_reason,
                created_at=pcoder_result.created_at,
            )

            if pcoder_result.status != "generated":
                state.generations.append(record)
                state.consecutive_failures += 1
                history.append(
                    EVENT_CANDIDATE_GENERATED,
                    {
                        "iteration": iteration,
                        "status": pcoder_result.status,
                        "generation_id": pcoder_result.generation_id,
                        "error_reason": pcoder_result.error_reason,
                    },
                )
                reason = stop_after_failure(
                    cfg,
                    consecutive_failures=state.consecutive_failures,
                    pcoder_failed=True,
                )
                if reason is not None:
                    history.append(
                        EVENT_STOP_CONDITION_MET,
                        {"stop_reason": reason, "iteration": iteration},
                    )
                    return reason
                history.append(EVENT_ITERATION_COMPLETED, {"iteration": iteration})
                continue

            candidate_hash = pcoder_result.candidate_hash or ""
            repeated_of = state.hash_owner(candidate_hash)
            if repeated_of is not None:
                record.repeated_of_candidate_id = repeated_of
                state.generations.append(record)
                state.repeated_candidate_ids.append(pcoder_result.candidate_id)
                state.consecutive_failures += 1
                history.append(
                    EVENT_CANDIDATE_REPEATED,
                    {
                        "iteration": iteration,
                        "candidate_id": pcoder_result.candidate_id,
                        "candidate_hash": candidate_hash,
                        "repeated_of_candidate_id": repeated_of,
                    },
                )
                reason = stop_on_repeat(cfg)
                if reason is not None:
                    history.append(
                        EVENT_STOP_CONDITION_MET,
                        {"stop_reason": reason, "iteration": iteration},
                    )
                    return reason
                # Soft repeat: nudge PCoder to mutate next iteration instead of aborting.
                self.pcoder.force_mutation = True
                fail_reason = stop_after_failure(
                    cfg,
                    consecutive_failures=state.consecutive_failures,
                    pcoder_failed=False,
                )
                if fail_reason is not None:
                    history.append(
                        EVENT_STOP_CONDITION_MET,
                        {"stop_reason": fail_reason, "iteration": iteration},
                    )
                    return fail_reason
                history.append(EVENT_ITERATION_COMPLETED, {"iteration": iteration})
                continue

            state.generations.append(record)
            state.generated_candidate_ids.append(pcoder_result.candidate_id)
            history.append(
                EVENT_CANDIDATE_GENERATED,
                {
                    "iteration": iteration,
                    "status": pcoder_result.status,
                    "candidate_id": pcoder_result.candidate_id,
                    "candidate_hash": candidate_hash,
                    "generation_id": pcoder_result.generation_id,
                },
            )

            evaluation = self._evaluate(
                spec=spec,
                baseline=baseline,
                designer_result=designer_result,
                candidate_id=pcoder_result.candidate_id,
                candidate_source=pcoder_result.source_code,
                iteration=iteration,
                cfg=cfg,
                history=history,
                source_candidate_id=code_source_id,
                analysis_source_candidate_id=analysis_source_id,
                generation_id=pcoder_result.generation_id,
            )
            state.record_evaluation(
                evaluation,
                lineage_source=code_source_id,
                source=pcoder_result.source_code,
            )
            history.append(EVENT_CANDIDATE_EVALUATED, _evaluation_payload(evaluation))

            if evaluation.evaluation_status == "completed":
                state.consecutive_failures = 0
            else:
                state.consecutive_failures += 1

            state.iterations_completed = iteration
            history.append(EVENT_ITERATION_COMPLETED, {"iteration": iteration})

            reason = stop_after_failure(
                cfg,
                consecutive_failures=state.consecutive_failures,
                pcoder_failed=False,
            )
            if reason is not None:
                history.append(
                    EVENT_STOP_CONDITION_MET,
                    {"stop_reason": reason, "iteration": iteration},
                )
                return reason

        return "MAX_ITERATIONS"

    def _evaluate(
        self,
        *,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        candidate_id: str,
        candidate_source: str,
        iteration: int,
        cfg: OptimizationConfig,
        history: OptimizationHistory,
        source_candidate_id: str | None,
        analysis_source_candidate_id: str | None,
        generation_id: str | None,
    ) -> CandidateEvaluation:
        history.append(
            EVENT_CANDIDATE_EVALUATION_STARTED,
            {"iteration": iteration, "candidate_id": candidate_id},
        )
        return self.evaluator.evaluate(
            spec=spec,
            baseline=baseline,
            designer_result=designer_result,
            candidate_id=candidate_id,
            candidate_source=candidate_source,
            iteration=iteration,
            source_candidate_id=source_candidate_id,
            analysis_source_candidate_id=analysis_source_candidate_id,
            generation_id=generation_id,
            run_judge=cfg.resolved_judge_policy() != "disabled",
            judge_policy=cfg.resolved_judge_policy(),
            objective=getattr(self, "objective", None),
        )

    def _finish(
        self,
        *,
        optimization_id: str,
        cfg: OptimizationConfig,
        digest: str,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        state: _LoopState,
        stop_reason: StopReason,
        started_at: str,
        runtime: float,
        history: OptimizationHistory,
    ) -> OptimizationResult:
        result = self._result(
            optimization_id=optimization_id,
            cfg=cfg,
            digest=digest,
            baseline=baseline,
            designer_result=designer_result,
            state=state,
            stop_reason=stop_reason,
            started_at=started_at,
            runtime=runtime,
        )
        write_optimization_result(self.runs_dir, result)
        history.append(
            EVENT_OPTIMIZATION_COMPLETED,
            {
                "status": result.status,
                "stop_reason": result.stop_reason,
                "iterations_completed": result.iterations_completed,
                "generated_candidate_ids": result.generated_candidate_ids,
                "valid_candidate_ids": result.valid_candidate_ids,
            },
        )
        return result

    def _result(
        self,
        *,
        optimization_id: str,
        cfg: OptimizationConfig,
        digest: str,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        state: _LoopState,
        stop_reason: StopReason,
        started_at: str,
        runtime: float,
        error_reason: str | None = None,
    ) -> OptimizationResult:
        return OptimizationResult(
            run_id=self.run_id,
            optimization_id=optimization_id,
            status=final_status(stop_reason),  # type: ignore[arg-type]
            strategy=cfg.strategy,
            spec_hash=digest,
            baseline_candidate_id=BASELINE_CANDIDATE_ID,
            baseline_generation_id=baseline.generation_id,
            design_id=designer_result.design_id,
            config=cfg,
            evaluations=list(state.evaluations),
            generations=list(state.generations),
            generated_candidate_ids=list(state.generated_candidate_ids),
            iterations_completed=state.iterations_completed,
            stop_reason=stop_reason,
            valid_candidate_ids=[
                e.candidate_id for e in state.evaluations if e.hard_gate_passed
            ],
            failed_candidate_ids=[
                e.candidate_id for e in state.evaluations if not e.hard_gate_passed
            ],
            repeated_candidate_ids=list(state.repeated_candidate_ids),
            candidate_hashes=dict(state.candidate_hashes),
            lineage=dict(state.lineage),
            model_metadata=self._model_metadata(),
            total_runtime_seconds=runtime,
            error_reason=error_reason,
            started_at=started_at,
            completed_at=utc_now(),
        )

    def _model_metadata(self) -> dict[str, str]:
        metadata: dict[str, str] = {}
        for role, agent in (
            ("judge", self.judge),
            ("analyzer", self.analyzer),
            ("pcoder", self.pcoder),
        ):
            provider = getattr(agent, "provider", None)
            model = getattr(agent, "model_name", None)
            if provider is not None:
                metadata[f"{role}_provider"] = str(provider)
            if model is not None:
                metadata[f"{role}_model"] = str(model)
        return metadata


class _LoopState:
    """Mutable loop bookkeeping. Deterministic Python only."""

    def __init__(self, *, baseline_source: str) -> None:
        self.baseline_source = baseline_source
        self.evaluations: list[CandidateEvaluation] = []
        self.generations: list[CandidateGenerationRecord] = []
        self.generated_candidate_ids: list[str] = []
        self.repeated_candidate_ids: list[str] = []
        self.candidate_hashes: dict[str, str] = {}
        self.lineage: dict[str, str] = {}
        self.consecutive_failures = 0
        self.iterations_completed = 0
        self._hash_owners: dict[str, str] = {}
        self._sources: dict[str, str] = {}
        self._latest_generated_id: str | None = None

    @property
    def latest_evaluation(self) -> CandidateEvaluation | None:
        return self.evaluations[-1] if self.evaluations else None

    def record_evaluation(
        self,
        evaluation: CandidateEvaluation,
        *,
        lineage_source: str | None,
        source: str,
    ) -> None:
        self.evaluations.append(evaluation)
        self.candidate_hashes[evaluation.candidate_id] = evaluation.candidate_hash
        self._hash_owners.setdefault(evaluation.candidate_hash, evaluation.candidate_id)
        self._sources[evaluation.candidate_id] = source
        if lineage_source is not None:
            self.lineage[evaluation.candidate_id] = lineage_source
            self._latest_generated_id = evaluation.candidate_id

    def hash_owner(self, candidate_hash: str) -> str | None:
        return self._hash_owners.get(candidate_hash)

    def resolve_code_source(self, cfg: OptimizationConfig) -> tuple[str, str, str]:
        """Return (code_source_candidate_id, source_text, source_strategy)."""
        if cfg.strategy == "independent" or self._latest_generated_id is None:
            return BASELINE_CANDIDATE_ID, self.baseline_source, "baseline"
        candidate_id = self._latest_generated_id
        return candidate_id, self._sources[candidate_id], "previous_candidate"


def _evaluation_payload(evaluation: CandidateEvaluation) -> dict[str, object]:
    """Compact history payload. IDs and hashes only, never source text."""
    execution = evaluation.execution_result
    electrical = evaluation.electrical_validation
    analysis = evaluation.analysis_result
    return {
        "iteration": evaluation.iteration,
        "candidate_id": evaluation.candidate_id,
        "candidate_hash": evaluation.candidate_hash,
        "evaluation_id": evaluation.evaluation_id,
        "execution_id": None if execution is None else execution.execution_id,
        "validation_id": None if electrical is None else electrical.validation_id,
        "analysis_id": None if analysis is None else analysis.analysis_id,
        "evaluation_status": evaluation.evaluation_status,
        "hard_gate_passed": evaluation.hard_gate_passed,
        "electrical_score": evaluation.objective.electrical_score,
    }


def _provenance_error(
    spec: DataCenterSpec,
    baseline: ProgrammerResult,
    designer_result: DesignerResult,
    digest: str,
) -> str | None:
    if baseline.status != "generated":
        return f"ProgrammerResult.status is {baseline.status!r}, expected generated"
    if designer_result.status != "designed":
        return f"DesignerResult.status is {designer_result.status!r}, expected designed"
    if not baseline.source_code.strip():
        return "baseline source is empty"
    recorded = baseline.generation_metadata.get("spec_hash")
    if recorded != digest:
        return f"spec_hash mismatch: spec={digest} programmer={recorded}"
    if designer_result.spec_hash != digest:
        return f"spec_hash mismatch: spec={digest} designer={designer_result.spec_hash}"
    if baseline.generation_id != designer_result.baseline_generation_id:
        return "baseline_generation_id mismatch: programmer vs designer"
    return None
