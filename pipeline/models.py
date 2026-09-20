"""Structured pipeline result. No electrical validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from designer.models import DesignerResult
from executor.models import ExecutionResult
from programmer.models import ProgrammerResult
from requirements.schema import DataCenterSpec, RequirementsAgentResult

PipelineStatus = Literal[
    "needs_clarification",
    "generation_failed",
    "design_failed",
    "success",
    "program_failed",
    "tests_failed",
    "timeout",
    "executor_error",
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
