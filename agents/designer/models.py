"""Structured Designer Agent models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agents.programmer.contracts import REQUIRED_COLUMNS, REQUIRED_ENTRYPOINT


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


TestCategory = Literal[
    "syntax",
    "unit",
    "interface",
    "shape",
    "bounds",
    "equation",
    "aggregation",
    "determinism",
    "edge_case",
    "specification",
    "output_contract",
]
DesignerStatus = Literal["designed", "design_failed"]


class TestCase(_StrictModel):
    __test__ = False

    id: str
    name: str
    category: TestCategory
    purpose: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    expected_behavior: str
    blocking: bool = True
    source_requirement: str | None = None


class TestPlan(_StrictModel):
    __test__ = False

    baseline_generation_id: str
    spec_hash: str
    tests: list[TestCase] = Field(default_factory=list)
    required_output_columns: list[str] = Field(default_factory=lambda: list(REQUIRED_COLUMNS))
    expected_entrypoint: str = REQUIRED_ENTRYPOINT
    warnings: list[str] = Field(default_factory=list)


class GeneratedTestFile(_OpenModel):
    relative_path: str
    content: str


class DesignerGeneration(_OpenModel):
    test_plan: TestPlan
    files: list[GeneratedTestFile] = Field(default_factory=list)
    explanation: str = ""
    warnings: list[str] = Field(default_factory=list)


class DesignerResult(_StrictModel):
    run_id: str
    design_id: str
    status: DesignerStatus
    spec_hash: str
    baseline_generation_id: str
    test_plan: TestPlan
    generated_test_files: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    model_provider: str | None = None
    model_name: str | None = None
    prompt_version: str
    created_at: str
