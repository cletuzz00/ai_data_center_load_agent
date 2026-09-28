"""Run Requirements → Programmer → Designer → CodeExecutor → … → PCoder one-shot.

No auto-repair loop. PCoder runs at most once after Analyzer when repair/improve
is recommended; does not re-run executor/validator. With ``run_pcoder=False`` the
pipeline stops after the Analyzer and never constructs or calls PCoder.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from agents.analyzer.agent import AnalyzerAgent
from agents.analyzer.provider import AnalyzerLLM
from agents.designer.agent import DesignerAgent
from agents.designer.provider import DesignerLLM
from engine.executor.executor import CodeExecutor
from agents.judge.agent import JudgeAgent
from agents.judge.provider import JudgeLLM
from shared.llm.factory import build_designer_llm, build_programmer_llm
from agents.pcoder.agent import PCoderAgent
from agents.pcoder.provider import PCoderLLM
from engine.feasibility.checker import FeasibilityChecker
from pipeline.models import PipelineResult, PipelineStatus
from agents.programmer.agent import ProgrammerAgent
from agents.programmer.provider import ProgrammerLLM
from agents.requirements.communicator import CommunicatorLLM
from agents.requirements.llm import RequirementsLLM
from agents.requirements.requirements_agent import RequirementsAgent
from agents.requirements.schema import RequirementsAgentResult
from engine.validation.validator import ElectricalValidator


class Pipeline:
    def __init__(
        self,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        models_config_path: Path | str | None = None,
        requirements_llm: RequirementsLLM | None = None,
        communicator_llm: CommunicatorLLM | None = None,
        programmer_llm: ProgrammerLLM | None = None,
        designer_llm: DesignerLLM | None = None,
        judge_llm: JudgeLLM | None = None,
        analyzer_llm: AnalyzerLLM | None = None,
        pcoder_llm: PCoderLLM | None = None,
        executor: CodeExecutor | None = None,
        run_pcoder: bool = True,
    ) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.models_config_path = models_config_path
        self.run_pcoder = run_pcoder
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
        self.pcoder: PCoderAgent | None = None
        if run_pcoder:
            self.pcoder = PCoderAgent(
                llm=pcoder_llm,
                runs_dir=runs_dir,
                run_id=self.run_id,
                models_config_path=models_config_path,
            )
        self.feasibility = FeasibilityChecker()

    def process_requirements(self, message: str) -> RequirementsAgentResult:
        return self.requirements.process(message)

    def run(self, messages: list[str]) -> PipelineResult:
        if not messages:
            raise ValueError("Pipeline.run requires at least one user message")
        latest: RequirementsAgentResult | None = None
        for message in messages:
            latest = self.process_requirements(message)
            if latest.status == "ready_for_programming":
                return self.continue_from_ready(latest)
        assert latest is not None
        return PipelineResult(
            status="needs_clarification",
            run_id=self.run_id,
            questions=list(latest.questions),
            spec=None,
            requirements_result=latest,
        )

    def continue_from_ready(self, requirements_result: RequirementsAgentResult) -> PipelineResult:
        if (
            requirements_result.status != "ready_for_programming"
            or requirements_result.spec is None
        ):
            return PipelineResult(
                status="needs_clarification",
                run_id=self.run_id,
                questions=list(requirements_result.questions),
                spec=None,
                requirements_result=requirements_result,
            )

        feasibility = self.feasibility.check(requirements_result.spec)
        if not feasibility.feasible:
            return PipelineResult(
                status="infeasible",
                run_id=self.run_id,
                spec=requirements_result.spec,
                requirements_result=requirements_result,
                error_reason=(
                    "FeasibilityChecker blocked programming: "
                    + "; ".join(i.message for i in feasibility.issues)
                ),
                questions=[i.message for i in feasibility.issues],
            )

        programmer_result = self.programmer.generate(
            requirements_result=requirements_result
        )
        if programmer_result.status != "generated":
            return PipelineResult(
                status="generation_failed",
                run_id=self.run_id,
                spec=requirements_result.spec,
                requirements_result=requirements_result,
                programmer_result=programmer_result,
            )

        designer_result = self.designer.design(
            requirements_result.spec,
            programmer_result,
            programmer_result.source_code,
        )
        if designer_result.status != "designed":
            return PipelineResult(
                status="design_failed",
                run_id=self.run_id,
                spec=requirements_result.spec,
                requirements_result=requirements_result,
                programmer_result=programmer_result,
                designer_result=designer_result,
            )

        execution_result = self.executor.execute(
            requirements_result.spec,
            programmer_result,
            designer_result,
        )
        electrical_validation_result = None
        judge_assessment = None
        analysis_result = None
        pcoder_result = None
        if requirements_result.spec is not None:
            # Always validate (returns validation_error when no CSV) so Analyzer
            # can diagnose execution failures.
            electrical_validation_result = self.electrical_validator.validate(
                requirements_result.spec,
                execution_result,
            )
            judge_assessment = self.judge.evaluate(
                requirements_result.spec,
                programmer_result,
                designer_result,
                execution_result,
                electrical_validation_result,
            )
            analysis_result = self.analyzer.analyze(
                requirements_result.spec,
                programmer_result,
                designer_result,
                execution_result,
                electrical_validation_result,
                judge_assessment,
            )
            if self.run_pcoder:
                pcoder_result = self._maybe_run_pcoder(
                    requirements_result.spec,
                    programmer_result,
                    analysis_result,
                )
        status: PipelineStatus
        if execution_result.status == "success":
            status = "success"
        else:
            status = execution_result.status
        return PipelineResult(
            status=status,
            run_id=self.run_id,
            spec=requirements_result.spec,
            requirements_result=requirements_result,
            programmer_result=programmer_result,
            designer_result=designer_result,
            execution_result=execution_result,
            electrical_validation_result=electrical_validation_result,
            judge_assessment=judge_assessment,
            analysis_result=analysis_result,
            pcoder_result=pcoder_result,
            stopped_before=None if self.run_pcoder else "pcoder",
        )

    def _maybe_run_pcoder(self, spec, programmer_result, analysis_result):
        if self.pcoder is None or analysis_result is None:
            return None
        if analysis_result.status != "completed":
            return None
        action = analysis_result.recommended_next_action
        if action == "no_change_needed":
            return self.pcoder.generate_improved_code(
                spec,
                programmer_result.source_code,
                analysis_result,
                source_candidate_id="baseline",
                source_strategy="baseline",
                programmer_generation_id=programmer_result.generation_id,
            )
        if action in {"repair_candidate", "improve_candidate"}:
            return self.pcoder.generate_improved_code(
                spec,
                programmer_result.source_code,
                analysis_result,
                source_candidate_id="baseline",
                source_strategy="baseline",
                programmer_generation_id=programmer_result.generation_id,
            )
        return None
