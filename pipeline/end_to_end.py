"""End-to-end agent runner: Requirements through Finalizer.

Skips Pipeline.continue_from_ready (one-shot eval/PCoder) so the baseline is
evaluated only inside OptimizationOrchestrator.

The measured library is on by default (soft guide vs in-repo peers; never
hard-blocks). Optional --measured-* still attaches a legacy single-dataset
validator. Use --no-measured-library to disable the library.
An outer repair loop retries programmer/designer/optimization until selection
succeeds or restart/wall-clock budgets are exhausted.
"""

from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

from agents.analyzer.agent import AnalyzerAgent
from agents.analyzer.provider import AnalyzerLLM
from agents.designer.agent import DesignerAgent
from agents.designer.provider import DesignerLLM
from engine.executor.executor import CodeExecutor
from engine.feasibility.checker import FeasibilityChecker
from engine.finalization.finalizer import Finalizer
from agents.judge.agent import JudgeAgent
from agents.judge.provider import JudgeLLM
from shared.llm.factory import build_designer_llm, build_programmer_llm
from engine.measured.library import MeasuredLibrary
from engine.measured.library_config import load_measured_library_config
from engine.measured.validation_config import (
    PipelineRetryConfig,
    load_pipeline_retry_config,
)
from engine.measured.validator import MeasuredRealismValidator
from engine.objectives.models import ObjectiveSpec
from engine.optimization.config import load_optimization_config
from engine.optimization.models import OptimizationConfig
from engine.optimization.orchestrator import OptimizationOrchestrator
from agents.pcoder.agent import PCoderAgent
from agents.pcoder.provider import PCoderLLM
from pipeline.models import EndToEndResult, EndToEndStatus
from agents.programmer.agent import ProgrammerAgent
from agents.programmer.provider import ProgrammerLLM
from agents.requirements.communicator import CommunicatorLLM
from agents.requirements.facility_defaults import apply_facility_spec_defaults
from agents.requirements.llm import RequirementsLLM
from agents.requirements.requirements_agent import RequirementsAgent
from agents.requirements.schema import RequirementsAgentResult
from agents.requirements.storage import append_history
from engine.selection.selector import CandidateSelector
from agents.summarizer.agent import SummarizerAgent
from agents.summarizer.provider import SummarizerLLM
from engine.validation.validator import ElectricalValidator

EVENT_MEASURED_VALIDATION_LOADED = "MEASURED_VALIDATION_LOADED"
EVENT_PIPELINE_RESTART = "PIPELINE_RESTART"
EVENT_PIPELINE_EXHAUSTED = "PIPELINE_EXHAUSTED"


class EndToEndRunner:
    """Requirements → Feasibility → Programmer → Designer → Opt → Select → Summarize → Finalize."""

    def __init__(
        self,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        models_config_path: Path | str | None = None,
        optimization_config_path: Path | str | None = None,
        pipeline_retry_config_path: Path | str | None = None,
        requirements_llm: RequirementsLLM | None = None,
        communicator_llm: CommunicatorLLM | None = None,
        programmer_llm: ProgrammerLLM | None = None,
        designer_llm: DesignerLLM | None = None,
        judge_llm: JudgeLLM | None = None,
        analyzer_llm: AnalyzerLLM | None = None,
        pcoder_llm: PCoderLLM | None = None,
        summarizer_llm: SummarizerLLM | None = None,
        executor: CodeExecutor | None = None,
        measured_dataset: Path | str | None = None,
        measured_manifest: Path | str | None = None,
        measured_library: MeasuredLibrary | None = None,
        enable_measured_library: bool = True,
    ) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.models_config_path = models_config_path
        self.optimization_config_path = optimization_config_path
        self.retry_config: PipelineRetryConfig = load_pipeline_retry_config(
            pipeline_retry_config_path
        )
        self.measured_dataset = measured_dataset
        self.measured_manifest = measured_manifest
        self.measured_validator: MeasuredRealismValidator | None = None
        self.measured_library: MeasuredLibrary | None = None
        self._measured_meta: dict[str, object] | None = None
        if measured_dataset is not None or measured_manifest is not None:
            if measured_dataset is None or measured_manifest is None:
                raise ValueError(
                    "measured_dataset and measured_manifest must both be set"
                )
            self.measured_validator = MeasuredRealismValidator(
                measured_dataset, measured_manifest
            )
            self._measured_meta = {
                "dataset_id": self.measured_validator.manifest.dataset_id,
                "mode": "validation_holdout",
                "holdout_rows": int(len(self.measured_validator.holdout)),
                "score_timestep_seconds": self.measured_validator.score_timestep,
                "source_csv": self.measured_validator.manifest.source_csv,
            }
        library_cfg = load_measured_library_config()
        if measured_library is not None:
            self.measured_library = measured_library
        elif enable_measured_library and library_cfg.enabled:
            self.measured_library = MeasuredLibrary(config=library_cfg)
        if self.measured_library is not None:
            meta = dict(self._measured_meta or {})
            meta.update(
                {
                    "mode": "measured_library_soft_guide",
                    "library_enabled": True,
                    "registry_path": library_cfg.registry_path,
                    "max_peers": library_cfg.max_peers,
                }
            )
            self._measured_meta = meta
        self.requirements = RequirementsAgent(
            llm=requirements_llm,
            communicator=communicator_llm,
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.programmer = ProgrammerAgent(
            llm=programmer_llm or build_programmer_llm(models_config_path),
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.designer = DesignerAgent(
            llm=designer_llm or build_designer_llm(models_config_path),
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
            max_design_attempts=self.retry_config.max_design_attempts,
        )
        self.executor = executor or CodeExecutor(runs_dir=runs_dir, run_id=self.run_id)
        self.electrical_validator = ElectricalValidator(runs_dir=runs_dir)
        self.judge = JudgeAgent(
            llm=judge_llm,
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.analyzer = AnalyzerAgent(
            llm=analyzer_llm,
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.pcoder = PCoderAgent(
            llm=pcoder_llm,
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.summarizer = SummarizerAgent(
            llm=summarizer_llm,
            runs_dir=runs_dir,
            run_id=self.run_id,
            models_config_path=models_config_path,
        )
        self.feasibility = FeasibilityChecker()
        self.selector = CandidateSelector(runs_dir=runs_dir, persist=True)
        self.finalizer = Finalizer(runs_dir=runs_dir)

    def process_requirements(self, message: str) -> RequirementsAgentResult:
        return self.requirements.process(message)

    def run(
        self,
        messages: list[str],
        *,
        objective: ObjectiveSpec | None = None,
        max_iterations: int | None = None,
        optimization_config: OptimizationConfig | None = None,
    ) -> EndToEndResult:
        if not messages:
            raise ValueError("EndToEndRunner.run requires at least one user message")
        self._record_measured_mode()
        latest: RequirementsAgentResult | None = None
        for message in messages:
            latest = self.process_requirements(message)
            if latest.status == "ready_for_programming":
                return self.continue_from_ready(
                    latest,
                    objective=objective,
                    max_iterations=max_iterations,
                    optimization_config=optimization_config,
                )
        assert latest is not None
        return EndToEndResult(
            status="needs_clarification",
            run_id=self.run_id,
            questions=list(latest.questions),
            objective=objective,
            requirements_result=latest,
        )

    def continue_from_ready(
        self,
        requirements_result: RequirementsAgentResult,
        *,
        objective: ObjectiveSpec | None = None,
        max_iterations: int | None = None,
        optimization_config: OptimizationConfig | None = None,
    ) -> EndToEndResult:
        if (
            requirements_result.status != "ready_for_programming"
            or requirements_result.spec is None
        ):
            return EndToEndResult(
                status="needs_clarification",
                run_id=self.run_id,
                questions=list(requirements_result.questions),
                objective=objective,
                requirements_result=requirements_result,
            )

        spec = apply_facility_spec_defaults(requirements_result.spec)
        if spec is not requirements_result.spec:
            requirements_result = requirements_result.model_copy(update={"spec": spec})
        self._record_measured_mode()
        feasibility = self.feasibility.check(spec, objective)
        if not feasibility.feasible:
            return EndToEndResult(
                status="infeasible",
                run_id=self.run_id,
                spec=spec,
                objective=objective,
                requirements_result=requirements_result,
                error_reason=(
                    "FeasibilityChecker blocked programming: "
                    + "; ".join(i.message for i in feasibility.issues)
                ),
                questions=[i.message for i in feasibility.issues],
            )

        cfg = optimization_config or load_optimization_config(
            self.optimization_config_path
        )
        if max_iterations is not None:
            cfg = cfg.model_copy(update={"max_iterations": max_iterations})
        if self.measured_library is not None or self.measured_validator is not None:
            # Measured soft-guide must not collapse the multi-candidate search.
            cfg = cfg.model_copy(
                update={
                    "stop_on_repeated_candidate": False,
                }
            )

        deadline = time.monotonic() + self.retry_config.wall_clock_seconds
        last_result: EndToEndResult | None = None

        for restart in range(self.retry_config.max_pipeline_restarts):
            if time.monotonic() >= deadline:
                break
            if restart > 0:
                append_history(
                    self.runs_dir,
                    self.run_id,
                    EVENT_PIPELINE_RESTART,
                    {
                        "restart": restart,
                        "reason": None
                        if last_result is None
                        else last_result.status,
                    },
                    revision_number=0,
                )

            attempt = self._attempt_generate_optimize_select(
                requirements_result=requirements_result,
                spec=spec,
                objective=objective,
                cfg=cfg,
            )
            last_result = attempt
            if attempt.status in {"success", "selected"}:
                return attempt
            # Retryable statuses: keep outer loop going.
            if attempt.status not in {
                "generation_failed",
                "design_failed",
                "no_eligible_candidate",
                "optimization_failed",
            }:
                return attempt

        assert last_result is not None
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_PIPELINE_EXHAUSTED,
            {
                "last_status": last_result.status,
                "max_pipeline_restarts": self.retry_config.max_pipeline_restarts,
                "wall_clock_seconds": self.retry_config.wall_clock_seconds,
            },
            revision_number=0,
        )
        return last_result.model_copy(
            update={
                "error_reason": (
                    (last_result.error_reason or last_result.status)
                    + " (exhausted_retries)"
                )
            }
        )

    def _attempt_generate_optimize_select(
        self,
        *,
        requirements_result: RequirementsAgentResult,
        spec,
        objective: ObjectiveSpec | None,
        cfg: OptimizationConfig,
    ) -> EndToEndResult:
        programmer_result = None
        previous_failure: dict[str, object] | None = None
        for attempt in range(self.retry_config.programmer_retries):
            programmer_result = self.programmer.generate(
                requirements_result=requirements_result,
                regenerate=attempt > 0 or previous_failure is not None,
                previous_failure=previous_failure,
            )
            if programmer_result.status != "generated":
                previous_failure = {
                    "status": "generation_failed",
                    "reasons": [
                        "; ".join(programmer_result.warnings)
                        or "ProgrammerAgent status is generation_failed"
                    ],
                    "program_stderr": "",
                    "source_code": programmer_result.source_code,
                }
                continue
            smoke = self.executor.smoke_run(spec, programmer_result)
            if smoke.ok:
                previous_failure = None
                break
            previous_failure = {
                "status": smoke.status,
                "reasons": list(smoke.reasons),
                "program_stderr": smoke.program_stderr,
                "source_code": programmer_result.source_code,
            }
            programmer_result = None
        assert programmer_result is not None or previous_failure is not None
        if programmer_result is None or programmer_result.status != "generated":
            return EndToEndResult(
                status="generation_failed",
                run_id=self.run_id,
                spec=spec,
                objective=objective,
                requirements_result=requirements_result,
                programmer_result=programmer_result,
                error_reason=(
                    "ProgrammerAgent failed smoke/generation after retries: "
                    + (
                        "; ".join(str(r) for r in (previous_failure or {}).get("reasons", []))
                        or "generation_failed"
                    )
                ),
            )

        designer_result = self.designer.design(
            spec,
            programmer_result,
            programmer_result.source_code,
        )
        if designer_result.status != "designed":
            return EndToEndResult(
                status="design_failed",
                run_id=self.run_id,
                spec=spec,
                objective=objective,
                requirements_result=requirements_result,
                programmer_result=programmer_result,
                designer_result=designer_result,
                error_reason="DesignerAgent status is design_failed",
            )

        orchestrator = OptimizationOrchestrator(
            runs_dir=self.runs_dir,
            run_id=self.run_id,
            models_config_path=self.models_config_path,
            optimization_config_path=self.optimization_config_path,
            executor=self.executor,
            validator=self.electrical_validator,
            judge=self.judge,
            analyzer=self.analyzer,
            pcoder=self.pcoder,
            designer=self.designer,
        )
        if self.measured_library is not None:
            orchestrator.set_measured_library(self.measured_library)
        if self.measured_validator is not None:
            orchestrator.set_measured_validator(self.measured_validator)

        optimization_result = orchestrator.run(
            spec,
            programmer_result,
            designer_result,
            config=cfg,
            objective=objective,
        )
        if optimization_result.status == "failed":
            return EndToEndResult(
                status="optimization_failed",
                run_id=self.run_id,
                spec=spec,
                objective=objective,
                requirements_result=requirements_result,
                programmer_result=programmer_result,
                designer_result=designer_result,
                optimization_result=optimization_result,
                error_reason=optimization_result.error_reason
                or optimization_result.stop_reason,
            )

        selection_result = self.selector.select(optimization_result, spec)
        summary_result = self.summarizer.summarize(
            spec, optimization_result, selection_result
        )
        finalization_result = self.finalizer.finalize(
            spec,
            optimization_result,
            selection_result,
            summary_result,
            objective=objective,
        )

        status = _map_final_status(selection_result.status, finalization_result.status)
        return EndToEndResult(
            status=status,
            run_id=self.run_id,
            spec=spec,
            objective=objective,
            requirements_result=requirements_result,
            programmer_result=programmer_result,
            designer_result=designer_result,
            optimization_result=optimization_result,
            selection_result=selection_result,
            summary_result=summary_result,
            finalization_result=finalization_result,
            error_reason=finalization_result.error_reason
            or selection_result.error_reason,
        )

    def _record_measured_mode(self) -> None:
        if self._measured_meta is None:
            return
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_MEASURED_VALIDATION_LOADED,
            dict(self._measured_meta),
            revision_number=0,
        )


def _map_final_status(
    selection_status: str,
    finalization_status: str,
) -> EndToEndStatus:
    if finalization_status == "finalization_failed":
        return "finalization_failed"
    if selection_status == "no_eligible_candidate":
        return "no_eligible_candidate"
    if selection_status == "selected" and finalization_status in {
        "completed",
        "completed_with_warnings",
    }:
        return "success"
    if selection_status == "selected":
        return "selected"
    return "finalization_failed"
