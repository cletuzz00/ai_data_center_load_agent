"""Run Requirements → Programmer → Designer → CodeExecutor. No auto-repair."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from designer.agent import DesignerAgent
from designer.provider import DesignerLLM
from executor.executor import CodeExecutor
from llm.factory import build_designer_llm, build_programmer_llm
from pipeline.models import PipelineResult, PipelineStatus
from programmer.agent import ProgrammerAgent
from programmer.provider import ProgrammerLLM
from requirements.communicator import CommunicatorLLM
from requirements.llm import RequirementsLLM
from requirements.requirements_agent import RequirementsAgent
from requirements.schema import RequirementsAgentResult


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
        executor: CodeExecutor | None = None,
    ) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.models_config_path = models_config_path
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
        )
