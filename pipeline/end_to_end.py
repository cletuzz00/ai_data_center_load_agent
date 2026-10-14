"""End-to-end agent runner: Requirements through Finalizer.

Skips Pipeline.continue_from_ready (one-shot eval/PCoder) so the baseline is
evaluated only inside OptimizationOrchestrator.
"""

from __future__ import annotations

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
from engine.measured.prior import build_measured_prior, prior_hash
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
from agents.requirements.llm import RequirementsLLM
from agents.requirements.requirements_agent import RequirementsAgent
from agents.requirements.schema import RequirementsAgentResult
from agents.requirements.storage import append_history
from engine.selection.selector import CandidateSelector
from agents.summarizer.agent import SummarizerAgent
from agents.summarizer.provider import SummarizerLLM
from engine.validation.validator import ElectricalValidator

EVENT_MEASURED_PRIOR_LOADED = "MEASURED_PRIOR_LOADED"


class EndToEndRunner:
    """Requirements → Feasibility → Programmer → Designer → Opt → Select → Summarize → Finalize."""

    def __init__(
        self,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        models_config_path: Path | str | None = None,
        optimization_config_path: Path | str | None = None,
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
    ) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.models_config_path = models_config_path
        self.optimization_config_path = optimization_config_path
        self.measured_dataset = measured_dataset
        self.measured_manifest = measured_manifest
        self.measured_prior: str | None = None
        self._measured_prior_meta: dict[str, object] | None = None
        if measured_dataset is not None or measured_manifest is not None:
            if measured_dataset is None or measured_manifest is None:
                raise ValueError(
                    "measured_dataset and measured_manifest must both be set"
                )
            prior_text, features, manifest = build_measured_prior(
                measured_dataset, measured_manifest
            )
            self.measured_prior = prior_text
            self._measured_prior_meta = {
                "dataset_id": manifest.dataset_id,
                "feature_version": features.feature_version,
                "prior_hash": prior_hash(prior_text),
                "n_samples_train": features.n_samples,
                "source_csv": manifest.source_csv,
            }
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
        self._record_measured_prior()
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

        spec = requirements_result.spec
        self._record_measured_prior()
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

        programmer_result = self.programmer.generate(
            requirements_result=requirements_result,
            measured_prior=self.measured_prior,
        )
        if programmer_result.status != "generated":
            return EndToEndResult(
                status="generation_failed",
                run_id=self.run_id,
                spec=spec,
                objective=objective,
                requirements_result=requirements_result,
                programmer_result=programmer_result,
                error_reason="ProgrammerAgent status is generation_failed",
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

        cfg = optimization_config or load_optimization_config(
            self.optimization_config_path
        )
        if max_iterations is not None:
            cfg = cfg.model_copy(update={"max_iterations": max_iterations})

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
        )
        optimization_result = orchestrator.run(
            spec,
            programmer_result,
            designer_result,
            config=cfg,
            objective=objective,
            measured_prior=self.measured_prior,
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

    def _record_measured_prior(self) -> None:
        if self._measured_prior_meta is None:
            return
        append_history(
            self.runs_dir,
            self.run_id,
            EVENT_MEASURED_PRIOR_LOADED,
            dict(self._measured_prior_meta),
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
