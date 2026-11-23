"""Structured Candidate Selector models.

Deterministic eligibility and lexicographic comparison only.
No LLM preference, no weighted composite score, no Summarizer packaging.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

POLICY_VERSION = "selection_v1"

SelectionStatus = Literal["selected", "no_eligible_candidate", "selection_error"]

ExclusionCode = Literal[
    "EXECUTION_FAILED",
    "TESTS_FAILED",
    "ELECTRICAL_VALIDATION_FAILED",
    "BLOCKING_VIOLATIONS",
    "MISSING_LOAD_PROFILE",
    "INCOMPLETE_EVALUATION",
    "PROVENANCE_MISMATCH",
    "BASELINE_DISALLOWED",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SelectionPolicy(_StrictModel):
    """Deterministic selection rules. Never hard-coded inside the selector."""

    require_execution_success: bool = True
    require_tests_pass: bool = True
    require_electrical_pass: bool = True
    allow_baseline: bool = True
    prefer_lower_objective_error: bool = True
    prefer_lower_workload_fit_error: bool = True
    prefer_higher_plausibility_margin: bool = True
    prefer_lower_measured_distance: bool = True
    prefer_lower_peak_capacity_utilization: bool = False
    prefer_lower_peak_ramp: bool = False
    prefer_lower_warning_count: bool = True
    use_electrical_score: bool = True
    use_judge_as_tiebreaker: bool = False
    tie_tolerance: float = 1.0e-6

    @field_validator("tie_tolerance")
    @classmethod
    def _non_negative_tolerance(cls, value: float) -> float:
        if value < 0:
            raise ValueError("tie_tolerance must be >= 0")
        return value


class CandidateEligibility(_StrictModel):
    candidate_id: str
    eligible: bool
    execution_passed: bool
    tests_passed: bool
    electrical_validation_passed: bool
    blocking_violation_count: int = 0
    required_artifacts_present: bool
    exclusion_reasons: list[str] = Field(default_factory=list)


class CandidateComparisonRecord(_StrictModel):
    """Transparent comparison facts for one candidate. Not a ranking score."""

    candidate_id: str
    eligible: bool
    electrical_score: float | None = None
    blocking_violation_count: int = 0
    warning_count: int = 0
    peak_facility_power_mw: float | None = None
    capacity_utilization_percent: float | None = None
    capacity_headroom_mw: float | None = None
    peak_ramp_mw_per_min: float | None = None
    total_energy_mwh: float | None = None
    runtime_seconds: float | None = None
    judge_verdict: str | None = None
    target_error_percent: float | None = None
    target_error_mw: float | None = None
    objective_score: float | None = None
    workload_fit_error: float | None = None
    plausibility_margin: float | None = None
    measured_best_distance: float | None = None
    candidate_hash: str
    iteration: int
    evaluation_id: str


class SelectedCandidate(_StrictModel):
    """Reference to the winning candidate. Does not package final artifacts."""

    candidate_id: str
    candidate_hash: str
    evaluation_id: str
    candidate_path: str | None = None


class SelectionResult(_StrictModel):
    run_id: str
    selection_id: str
    optimization_id: str
    status: SelectionStatus
    spec_hash: str
    selected_candidate_id: str | None = None
    selected_candidate_hash: str | None = None
    selected_evaluation_id: str | None = None
    selected_candidate_path: str | None = None
    selected_candidate: SelectedCandidate | None = None
    best_diagnostic_candidate_id: str | None = None
    eligibility_results: list[CandidateEligibility] = Field(default_factory=list)
    comparison_records: list[CandidateComparisonRecord] = Field(default_factory=list)
    selection_reason: str
    policy_version: str = POLICY_VERSION
    policy_hash: str
    policy: SelectionPolicy
    error_reason: str | None = None
    created_at: str
