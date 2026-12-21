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
    SuiteRepairRecord,
)
from engine.optimization.stopping import (
    final_status,
    in_variant_mode,
    stop_after_failure,
    stop_before_iteration,
    stop_on_repeat,
)
from engine.optimization.suite_defects import defect_messages, detect_suite_defects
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
        designer=None,
    ) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.optimization_config_path = optimization_config_path
        self.objective: ObjectiveSpec | None = None
        self.designer = designer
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
        self.measured_validator = None  # legacy single-dataset
        self.measured_library = None  # set via set_measured_library()

    def set_measured_validator(self, validator) -> None:
        """Optional MeasuredRealismValidator used during candidate evaluation."""
        self.measured_validator = validator
        if hasattr(self.evaluator, "measured_validator"):
            self.evaluator.measured_validator = validator

    def set_measured_library(self, library) -> None:
        """Always-on MeasuredLibrary soft guide (never hard-blocks)."""
        self.measured_library = library
        if hasattr(self.evaluator, "measured_library"):
            self.evaluator.measured_library = library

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
        current_designer = designer_result
        for iteration in range(1, cfg.max_iterations + 1):
            previous = state.latest_evaluation
            reason = stop_before_iteration(
                previous,
                cfg,
                consecutive_failures=state.consecutive_failures,
                distinct_valid_count=state.distinct_valid_count(),
            )
            if reason is not None:
                history.append(
                    EVENT_STOP_CONDITION_MET,
                    {"stop_reason": reason, "iteration": iteration},
                )
                return reason
            assert previous is not None and previous.analysis_result is not None

            # Suite defect: same test fails every electrically-valid candidate.
            if len(state.suite_repairs) < cfg.max_suite_repairs:
                defects = detect_suite_defects(state.evaluations, cfg)
                if defects:
                    repaired = self._repair_suite(
                        spec=spec,
                        baseline=baseline,
                        designer_result=current_designer,
                        defects=defects,
                        iteration=iteration,
                        state=state,
                        cfg=cfg,
                        history=history,
                    )
                    if repaired is not None:
                        current_designer = repaired
                        # Re-evaluate prior candidates against the new suite.
                        self._reevaluate_after_suite_repair(
                            spec=spec,
                            baseline=baseline,
                            designer_result=current_designer,
                            cfg=cfg,
                            state=state,
                            history=history,
                            iteration=iteration,
                        )
                        continue

            history.append(EVENT_ITERATION_STARTED, {"iteration": iteration})
            variant = in_variant_mode(cfg, state.distinct_valid_count())
            code_source_id, code_source, source_strategy = state.resolve_code_source(
                cfg, prefer_best=True
            )
            analysis = previous.analysis_result
            analysis_source_id = previous.candidate_id
            if variant and state.best_evaluation is not None:
                # Drive variants from the best valid candidate's analysis.
                analysis = state.best_evaluation.analysis_result or analysis
                analysis_source_id = state.best_evaluation.candidate_id

            history.append(
                EVENT_CANDIDATE_GENERATION_STARTED,
                {
                    "iteration": iteration,
                    "code_source_candidate_id": code_source_id,
                    "analysis_source_candidate_id": analysis_source_id,
                    "source_strategy": source_strategy,
                    "analysis_id": analysis.analysis_id,
                    "variant_mode": variant,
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
                force_mutation=self.pcoder.force_mutation or variant,
                variant_mode=variant,
                attempt_history=state.attempt_history(),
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
                mode="variant" if variant else "repair",
                candidate_hash=pcoder_result.candidate_hash,
                analysis_id=pcoder_result.analysis_id,
                error_reason=pcoder_result.error_reason,
                created_at=pcoder_result.created_at,
            )

            if pcoder_result.status != "generated":
                state.generations.append(record)
                state.consecutive_failures += 1
                state.consecutive_duplicates = 0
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
                state.consecutive_duplicates += 1
                history.append(
                    EVENT_CANDIDATE_REPEATED,
                    {
                        "iteration": iteration,
                        "candidate_id": pcoder_result.candidate_id,
                        "candidate_hash": candidate_hash,
                        "repeated_of_candidate_id": repeated_of,
                    },
                )
                reason = stop_on_repeat(
                    cfg, consecutive_duplicates=state.consecutive_duplicates
                )
                if reason is not None:
                    history.append(
                        EVENT_STOP_CONDITION_MET,
                        {"stop_reason": reason, "iteration": iteration},
                    )
                    return reason
                self.pcoder.force_mutation = True
                history.append(EVENT_ITERATION_COMPLETED, {"iteration": iteration})
                continue

            state.generations.append(record)
            state.generated_candidate_ids.append(pcoder_result.candidate_id)
            state.consecutive_duplicates = 0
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
                designer_result=current_designer,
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

    def _repair_suite(
        self,
        *,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        defects: list,
        iteration: int,
        state: _LoopState,
        cfg: OptimizationConfig,
        history: OptimizationHistory,
    ) -> DesignerResult | None:
        """Ask Designer to fix suite defects; return new DesignerResult or None."""
        messages = defect_messages(defects)
        repair_index = len(state.suite_repairs) + 1
        redesigned = self._designer_redesign(
            spec, baseline, designer_result, prior_errors=messages
        )
        record = SuiteRepairRecord(
            repair_index=repair_index,
            iteration=iteration,
            previous_design_id=designer_result.design_id,
            new_design_id=None if redesigned is None else redesigned.design_id,
            status="repaired"
            if redesigned is not None and redesigned.status == "designed"
            else "repair_failed",
            defects=list(defects),
            error_reason=None
            if redesigned is not None and redesigned.status == "designed"
            else (None if redesigned is None else redesigned.status),
            created_at=utc_now(),
        )
        if redesigned is None or redesigned.status != "designed":
            state.suite_repairs.append(record)
            return None
        state.suite_repairs.append(record)
        history.append(
            EVENT_ITERATION_COMPLETED,
            {
                "suite_repair": repair_index,
                "new_design_id": redesigned.design_id,
                "defects": [d.test_id for d in defects],
            },
        )
        return redesigned

    def _designer_redesign(
        self,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        *,
        prior_errors: list[str],
    ) -> DesignerResult | None:
        """Call Designer.design again with suite-defect feedback in the prompt."""
        del designer_result
        agent = getattr(self, "designer", None)
        if agent is None:
            from agents.designer.agent import DesignerAgent

            agent = DesignerAgent(
                runs_dir=self.runs_dir,
                run_id=self.run_id,
            )
            self.designer = agent
        return agent.design(
            spec,
            baseline,
            baseline.source_code,
            prior_errors=prior_errors,
        )

    def _reevaluate_after_suite_repair(
        self,
        *,
        spec: DataCenterSpec,
        baseline: ProgrammerResult,
        designer_result: DesignerResult,
        cfg: OptimizationConfig,
        state: _LoopState,
        history: OptimizationHistory,
        iteration: int,
    ) -> None:
        """Re-run tests for candidates that previously failed only on suite defects."""
        to_retry = [
            e
            for e in list(state.evaluations)
            if e.execution_result is not None
            and e.execution_result.status == "tests_failed"
            and e.electrical_validation is not None
            and e.electrical_validation.passed
        ]
        for old in to_retry:
            source = state._sources.get(old.candidate_id)
            if not source:
                continue
            state.superseded_evaluations.append(old)
            new_eval = self._evaluate(
                spec=spec,
                baseline=baseline,
                designer_result=designer_result,
                candidate_id=old.candidate_id,
                candidate_source=source,
                iteration=iteration,
                cfg=cfg,
                history=history,
                source_candidate_id=old.source_candidate_id,
                analysis_source_candidate_id=old.analysis_source_candidate_id,
                generation_id=old.generation_id,
            )
            # Replace in-place in evaluations list.
            for index, existing in enumerate(state.evaluations):
                if existing.candidate_id == old.candidate_id and existing.evaluation_id == old.evaluation_id:
                    state.evaluations[index] = new_eval
                    break
            state._refresh_best()
            history.append(EVENT_CANDIDATE_EVALUATED, _evaluation_payload(new_eval))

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
            distinct_valid_candidate_ids=state.distinct_valid_ids(),
            failed_candidate_ids=[
                e.candidate_id for e in state.evaluations if not e.hard_gate_passed
            ],
            repeated_candidate_ids=list(state.repeated_candidate_ids),
            suite_repairs=list(state.suite_repairs),
            superseded_evaluations=list(state.superseded_evaluations),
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
        self.suite_repairs: list[SuiteRepairRecord] = []
        self.superseded_evaluations: list[CandidateEvaluation] = []
        self.candidate_hashes: dict[str, str] = {}
        self.lineage: dict[str, str] = {}
        self.consecutive_failures = 0
        self.consecutive_duplicates = 0
        self.iterations_completed = 0
        self._hash_owners: dict[str, str] = {}
        self._profile_owners: dict[str, str] = {}
        self._sources: dict[str, str] = {}
        self._latest_generated_id: str | None = None
        self.best_evaluation: CandidateEvaluation | None = None

    @property
    def latest_evaluation(self) -> CandidateEvaluation | None:
        return self.evaluations[-1] if self.evaluations else None

    def distinct_valid_count(self) -> int:
        return len(self.distinct_valid_ids())

    def distinct_valid_ids(self) -> list[str]:
        seen: set[str] = set()
        ids: list[str] = []
        for evaluation in self.evaluations:
            if not evaluation.hard_gate_passed:
                continue
            key = evaluation.profile_hash or evaluation.candidate_hash
            if key in seen:
                continue
            seen.add(key)
            ids.append(evaluation.candidate_id)
        return ids

    def record_evaluation(
        self,
        evaluation: CandidateEvaluation,
        *,
        lineage_source: str | None,
        source: str,
    ) -> None:
        if (
            evaluation.profile_hash
            and evaluation.profile_hash in self._profile_owners
            and self._profile_owners[evaluation.profile_hash] != evaluation.candidate_id
        ):
            evaluation = evaluation.model_copy(
                update={
                    "duplicate_profile_of": self._profile_owners[evaluation.profile_hash]
                }
            )
        self.evaluations.append(evaluation)
        self.candidate_hashes[evaluation.candidate_id] = evaluation.candidate_hash
        self._hash_owners.setdefault(evaluation.candidate_hash, evaluation.candidate_id)
        if evaluation.profile_hash:
            self._profile_owners.setdefault(
                evaluation.profile_hash, evaluation.candidate_id
            )
        self._sources[evaluation.candidate_id] = source
        if lineage_source is not None:
            self.lineage[evaluation.candidate_id] = lineage_source
            self._latest_generated_id = evaluation.candidate_id
        self._refresh_best()

    def _refresh_best(self) -> None:
        best: CandidateEvaluation | None = None
        best_key: tuple | None = None
        for evaluation in self.evaluations:
            if not evaluation.hard_gate_passed:
                continue
            obj = evaluation.objective
            err = obj.target_error_percent
            score = obj.electrical_score
            key = (
                err if err is not None else float("inf"),
                -(score if score is not None else float("-inf")),
                evaluation.candidate_id,
            )
            if best_key is None or key < best_key:
                best_key = key
                best = evaluation
        self.best_evaluation = best

    def hash_owner(self, candidate_hash: str) -> str | None:
        return self._hash_owners.get(candidate_hash)

    def attempt_history(self) -> list[dict]:
        history: list[dict] = []
        for evaluation in self.evaluations[-8:]:
            execution = evaluation.execution_result
            electrical = evaluation.electrical_validation
            history.append(
                {
                    "candidate_id": evaluation.candidate_id,
                    "hard_gate_passed": evaluation.hard_gate_passed,
                    "execution_status": None if execution is None else execution.status,
                    "tests_failed": None if execution is None else execution.tests_failed,
                    "electrical_passed": None
                    if electrical is None
                    else electrical.passed,
                    "blocking_codes": []
                    if electrical is None
                    else [v.code for v in electrical.blocking_violations],
                    "duplicate_profile_of": evaluation.duplicate_profile_of,
                }
            )
        return history

    def resolve_code_source(
        self, cfg: OptimizationConfig, *, prefer_best: bool = False
    ) -> tuple[str, str, str]:
        """Return (code_source_candidate_id, source_text, source_strategy)."""
        if cfg.strategy == "independent" or self._latest_generated_id is None:
            return BASELINE_CANDIDATE_ID, self.baseline_source, "baseline"
        if prefer_best and self.best_evaluation is not None:
            candidate_id = self.best_evaluation.candidate_id
            return candidate_id, self._sources[candidate_id], "previous_candidate"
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
