"""Structured Judge Agent models. Advisory qualitative assessment only."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PROMPT_VERSION = "judge_v1"

JudgeStatus = Literal["completed", "judge_error"]
JudgeVerdict = Literal[
    "acceptable",
    "acceptable_with_concerns",
    "needs_improvement",
    "invalid_due_to_hard_failure",
]
CoverageStatus = Literal[
    "implemented",
    "partially_implemented",
    "not_implemented",
    "not_applicable",
    "uncertain",
]
IssueCategory = Literal[
    "requirements",
    "implementation",
    "workload_model",
    "testing",
    "electrical",
    "assumption",
    "maintainability",
    "robustness",
    "provenance",
]
IssueSeverity = Literal["low", "medium", "high", "critical"]
RecommendationPriority = Literal["low", "medium", "high"]
RecommendationTarget = Literal[
    "programmer",
    "designer",
    "analyzer",
    "pcoder",
    "requirements",
    "validator",
]


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HardGateSummary(_StrictModel):
    """Copied from deterministic systems. Never LLM-authored."""

    program_executed_successfully: bool
    tests_passed: bool
    electrical_validation_passed: bool
    blocking_violation_count: int
    deterministic_score: float | None


class RequirementCoverageItem(_OpenModel):
    field: str
    status: CoverageStatus = "uncertain"
    evidence: str = ""


class RequirementCoverageAssessment(_OpenModel):
    items: list[RequirementCoverageItem] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    questionable_requirements: list[str] = Field(default_factory=list)


class ImplementationAssessment(_OpenModel):
    follows_model_contract: bool | None = None
    uses_specification_consistently: bool | None = None
    workload_model_reasonable: bool | None = None
    deterministic_when_required: bool | None = None
    unnecessary_hardcoding_detected: bool = False
    suspicious_shortcuts_detected: bool = False
    comments: list[str] = Field(default_factory=list)


class TestAssessment(_OpenModel):
    __test__ = False

    tests_relevant_to_spec: bool | None = None
    major_requirements_tested: bool | None = None
    important_gaps: list[str] = Field(default_factory=list)
    redundant_tests: list[str] = Field(default_factory=list)
    suspicious_tests: list[str] = Field(default_factory=list)
    comments: list[str] = Field(default_factory=list)


class ElectricalInterpretation(_OpenModel):
    deterministic_validation_passed: bool
    important_violations: list[str] = Field(default_factory=list)
    important_warnings: list[str] = Field(default_factory=list)
    engineering_comments: list[str] = Field(default_factory=list)


class JudgeIssue(_OpenModel):
    id: str
    category: IssueCategory = "implementation"
    severity: IssueSeverity = "medium"
    title: str = ""
    description: str = ""
    evidence: list[str] = Field(default_factory=list)
    affected_requirements: list[str] = Field(default_factory=list)
    deterministic_reference: str | None = None
    suggested_action: str | None = None


class JudgeRecommendation(_OpenModel):
    priority: RecommendationPriority = "medium"
    target: RecommendationTarget = "analyzer"
    description: str = ""
    rationale: str = ""
    related_issue_ids: list[str] = Field(default_factory=list)


class JudgeLLMResponse(_OpenModel):
    """Intermediate structured LLM output. Not authoritative for hard gates."""

    proposed_verdict: JudgeVerdict | str = "needs_improvement"
    requirement_coverage: RequirementCoverageAssessment = Field(
        default_factory=RequirementCoverageAssessment
    )
    implementation_assessment: ImplementationAssessment = Field(
        default_factory=ImplementationAssessment
    )
    test_assessment: TestAssessment = Field(default_factory=TestAssessment)
    electrical_comments: list[str] = Field(default_factory=list)
    issues: list[JudgeIssue] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    recommendations: list[JudgeRecommendation] = Field(default_factory=list)
    confidence: float = 0.5


class JudgeAssessment(_StrictModel):
    """Final trusted assessment. Advisory; does not override deterministic results."""

    run_id: str
    judge_id: str
    status: JudgeStatus
    spec_hash: str
    baseline_generation_id: str
    design_id: str | None
    execution_id: str
    validation_id: str
    verdict: JudgeVerdict
    hard_gate_summary: HardGateSummary
    requirement_coverage: RequirementCoverageAssessment = Field(
        default_factory=RequirementCoverageAssessment
    )
    implementation_assessment: ImplementationAssessment = Field(
        default_factory=ImplementationAssessment
    )
    test_assessment: TestAssessment = Field(default_factory=TestAssessment)
    electrical_interpretation: ElectricalInterpretation
    issues: list[JudgeIssue] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    recommendations: list[JudgeRecommendation] = Field(default_factory=list)
    confidence: float
    model_provider: str
    model_name: str
    prompt_version: str = PROMPT_VERSION
    prompt_hash: str | None = None
    baseline_hash: str | None = None
    created_at: str
    error_reason: str | None = None
    post_process_warnings: list[str] = Field(default_factory=list)
    source_truncated: bool = False
    context_metadata: dict[str, Any] = Field(default_factory=dict)
