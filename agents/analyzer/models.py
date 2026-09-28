"""Structured Analyzer Agent models. Diagnosis + remediation plan for PCoder."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PROMPT_VERSION = "analyzer_v1"

AnalysisStatus = Literal["completed", "analysis_error"]
CandidateState = Literal[
    "execution_failure",
    "test_failure",
    "electrical_failure",
    "valid_with_improvements",
    "valid",
]
RecommendedNextAction = Literal[
    "repair_candidate",
    "improve_candidate",
    "no_change_needed",
]
RootCauseCategory = Literal[
    "syntax",
    "runtime",
    "interface",
    "testing",
    "requirements",
    "gpu_model",
    "server_model",
    "it_aggregation",
    "facility_model",
    "capacity",
    "power_factor",
    "reactive_power",
    "ramp_rate",
    "workload_model",
    "determinism",
    "maintainability",
    "other",
]
Severity = Literal["low", "medium", "high", "critical"]
Risk = Literal["low", "medium", "high"]


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RootCause(_OpenModel):
    id: str
    category: RootCauseCategory = "other"
    severity: Severity = "medium"
    description: str = ""
    evidence: list[str] = Field(default_factory=list)
    likely_code_locations: list[str] = Field(default_factory=list)
    related_violation_codes: list[str] = Field(default_factory=list)
    related_test_failures: list[str] = Field(default_factory=list)


class ImprovementAction(_OpenModel):
    id: str
    priority: int = 1
    category: str = "other"
    target_location: str | None = None
    description: str = ""
    rationale: str = ""
    addresses_root_causes: list[str] = Field(default_factory=list)
    required_constraints: list[str] = Field(default_factory=list)
    expected_effect: str = ""
    risk: Risk = "medium"
    verification: list[str] = Field(default_factory=list)


class PreservationConstraint(_OpenModel):
    id: str
    description: str = ""
    evidence_source: str = ""


class EvidenceSummary(_StrictModel):
    execution_status: str
    tests_passed: int | None = None
    tests_failed: int | None = None
    electrical_passed: bool
    electrical_score: float | None = None
    blocking_violation_codes: list[str] = Field(default_factory=list)
    judge_verdict: str | None = None
    judge_status: str | None = None
    source_truncated: bool = False
    logs_truncated: bool = False
    check_pass_fail: dict[str, str] = Field(default_factory=dict)


class AnalyzerLLMResponse(_OpenModel):
    root_causes: list[RootCause] = Field(default_factory=list)
    improvement_actions: list[ImprovementAction] = Field(default_factory=list)
    constraints_to_preserve: list[PreservationConstraint] = Field(default_factory=list)
    do_not_change: list[str] = Field(default_factory=list)
    explanation: str = ""


class AnalysisResult(_StrictModel):
    run_id: str
    analysis_id: str
    status: AnalysisStatus
    candidate_id: str
    spec_hash: str
    execution_id: str
    validation_id: str
    judge_id: str | None
    candidate_state: CandidateState
    root_causes: list[RootCause] = Field(default_factory=list)
    improvement_actions: list[ImprovementAction] = Field(default_factory=list)
    constraints_to_preserve: list[PreservationConstraint] = Field(default_factory=list)
    do_not_change: list[str] = Field(default_factory=list)
    evidence_summary: EvidenceSummary
    recommended_next_action: RecommendedNextAction
    model_provider: str
    model_name: str
    prompt_version: str = PROMPT_VERSION
    prompt_hash: str | None = None
    candidate_source_hash: str | None = None
    created_at: str
    error_reason: str | None = None
    post_process_warnings: list[str] = Field(default_factory=list)
    explanation: str = ""
    context_metadata: dict[str, Any] = Field(default_factory=dict)
