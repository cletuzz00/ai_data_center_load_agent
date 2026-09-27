"""Structured pipeline result."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from analyzer.models import AnalysisResult
from designer.models import DesignerResult
from executor.models import ExecutionResult
from finalization.models import FinalizationResult
from judge.models import JudgeAssessment
from objectives.models import ObjectiveSpec
from optimization.models import OptimizationResult
from pcoder.models import PCoderResult
from programmer.models import ProgrammerResult
from requirements.schema import DataCenterSpec, RequirementsAgentResult
from selection.models import SelectionResult
from summarizer.models import SummaryResult
from validation.models import ElectricalValidationResult

PipelineStatus = Literal[
    "needs_clarification",
    "generation_failed",
    "design_failed",
    "infeasible",
    "success",
    "program_failed",
    "tests_failed",
    "timeout",
    "executor_error",
]

EndToEndStatus = Literal[
    "needs_clarification",
    "infeasible",
    "generation_failed",
    "design_failed",
    "optimization_failed",
    "selected",
    "no_eligible_candidate",
    "finalization_failed",
    "success",
]


class PipelineResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: PipelineStatus
    run_id: str
    questions: list[str] = Field(default_factory=list)
    spec: DataCenterSpec | None = None
    requirements_result: RequirementsAgentResult | None = None
    programmer_result: ProgrammerResult | None = None
    designer_result: DesignerResult | None = None
    execution_result: ExecutionResult | None = None
    electrical_validation_result: ElectricalValidationResult | None = None
    judge_assessment: JudgeAssessment | None = None
    analysis_result: AnalysisResult | None = None
    pcoder_result: PCoderResult | None = None
    error_reason: str | None = None


class EndToEndResult(BaseModel):
    """Full agent path: Requirements through Finalizer (not the one-shot Pipeline)."""

    model_config = ConfigDict(extra="forbid")

    status: EndToEndStatus
    run_id: str
    questions: list[str] = Field(default_factory=list)
    spec: DataCenterSpec | None = None
    objective: ObjectiveSpec | None = None
    requirements_result: RequirementsAgentResult | None = None
    programmer_result: ProgrammerResult | None = None
    designer_result: DesignerResult | None = None
    optimization_result: OptimizationResult | None = None
    selection_result: SelectionResult | None = None
    summary_result: SummaryResult | None = None
    finalization_result: FinalizationResult | None = None
    error_reason: str | None = None
