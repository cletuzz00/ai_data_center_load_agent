"""Structured Optimization Orchestrator models.

Deterministic coordination records only. No electrical equations, no LLM prompts,
no candidate selection, no combined ranking score.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agents.analyzer.models import AnalysisResult
from shared.candidates.record import CandidateRecord
from engine.executor.models import ExecutionResult
from agents.judge.models import JudgeAssessment
from engine.measured.models import MeasuredValidationResult
from engine.objectives.models import ObjectiveEvaluationResult
from engine.validation.models import ElectricalValidationResult

BASELINE_CANDIDATE_ID = "baseline"

OptimizationStrategy = Literal["iterative", "independent"]
JudgePolicy = Literal["always", "valid_candidates_only", "disabled"]

EvaluationStatus = Literal[
    "completed",
    "execution_failed",
    "validation_failed",
    "judge_failed",
    "analysis_failed",
    "incomplete",
]

OptimizationStatus = Literal["completed", "stopped_early", "failed"]

StopReason = Literal[
    "MAX_ITERATIONS",
    "NO_CHANGE_NEEDED",
    "REPEATED_CANDIDATE",
    "TOO_MANY_CONSECUTIVE_FAILURES",
    "PCODER_FAILED",
    "ANALYZER_FAILED",
    "VALID_CANDIDATE_FOUND",
    "ENOUGH_VALID_CANDIDATES",
    "MANUAL_POLICY_STOP",
    "PROVENANCE_ERROR",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OptimizationConfig(_StrictModel):
    """Loop policy. Never hard-coded inside the orchestrator.

    min_valid_candidates is the number of *distinct* candidates that must pass
    every hard gate before the loop stops early (distinct = different load
    profile). 0 disables the target, so the loop runs until another stop rule
    fires. The legacy key ``stop_when_valid`` is still read: true -> 1,
    false -> 0.
    """

    max_iterations: int = 25
    strategy: OptimizationStrategy = "iterative"
    judge_policy: JudgePolicy = "valid_candidates_only"
    # Legacy bool retained for YAML compatibility; prefer judge_policy.
    run_judge: bool | None = None
    min_valid_candidates: int = 5
    # After the first valid candidate, ask PCoder for different valid
    # realisations instead of stopping or repeating the same repair.
    generate_variants: bool = True
    stop_when_no_change_needed: bool = True
    stop_on_repeated_candidate: bool = False
    # Duplicates are counted apart from real failures.
    max_consecutive_duplicates: int = 5
    max_consecutive_failures: int = 10
    # Test-suite defect handling (a test that fails for every candidate).
    max_suite_repairs: int = 2
    suite_defect_min_candidates: int = 2
    # Assertion failures are weaker evidence of a test defect than errors in
    # the test code itself, so they need more candidates. 0 disables.
    suite_defect_assertion_min_candidates: int = 4
    evaluate_baseline: bool = True
    preserve_all_candidates: bool = True

    @model_validator(mode="before")
    @classmethod
    def _map_legacy_stop_when_valid(cls, data: object) -> object:
        if not isinstance(data, dict) or "stop_when_valid" not in data:
            return data
        payload = dict(data)
        legacy = payload.pop("stop_when_valid")
        if "min_valid_candidates" not in payload and legacy is not None:
            payload["min_valid_candidates"] = 1 if legacy else 0
        return payload

    @field_validator("max_iterations")
    @classmethod
    def _positive_iterations(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_iterations must be >= 1")
        return value

    @field_validator("max_consecutive_failures")
    @classmethod
    def _positive_failures(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        return value

    @field_validator("max_consecutive_duplicates")
    @classmethod
    def _positive_duplicates(cls, value: int) -> int:
        if value < 1:
            raise ValueError("max_consecutive_duplicates must be >= 1")
        return value

    @field_validator(
        "min_valid_candidates",
        "max_suite_repairs",
        "suite_defect_assertion_min_candidates",
    )
    @classmethod
    def _non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("value must be >= 0")
        return value

    @field_validator("suite_defect_min_candidates")
    @classmethod
    def _at_least_two(cls, value: int) -> int:
        if value < 2:
            raise ValueError("suite_defect_min_candidates must be >= 2")
        return value

    def resolved_judge_policy(self) -> JudgePolicy:
        if self.run_judge is False:
            return "disabled"
        if self.run_judge is True:
            return "always"
        return self.judge_policy

    def variant_mode_enabled(self) -> bool:
        return self.generate_variants and self.min_valid_candidates > 1


class ObjectiveSnapshot(_StrictModel):
    """Comparison data only. Deterministic facts kept apart from LLM opinions."""

    execution_status: str | None = None
    tests_passed: int | None = None
    tests_failed: int | None = None
    electrical_validation_passed: bool = False
    electrical_score: float | None = None
    blocking_violation_count: int = 0
    warning_count: int = 0
    blocking_violation_codes: list[str] = Field(default_factory=list)
    peak_facility_power_mw: float | None = None
    peak_total_power_mw: float | None = None
    site_capacity_mw: float | None = None
    capacity_exceedance_mw: float | None = None
    peak_ramp_mw_per_min: float | None = None
    facility_energy_mwh: float | None = None
    target_total_power_mw: float | None = None
    target_error_mw: float | None = None
    target_error_percent: float | None = None
    objective_score: float | None = None
    judge_verdict: str | None = None
    judge_status: str | None = None
    judge_issue_count: int = 0
    analyzer_next_action: str | None = None
    analyzer_candidate_state: str | None = None
    execution_runtime_seconds: float | None = None
    evaluation_runtime_seconds: float | None = None


class CandidateEvaluation(_StrictModel):
    """One structured record of what happened to one candidate."""

    candidate_id: str
    candidate_hash: str
    source_candidate_id: str | None = None
    analysis_source_candidate_id: str | None = None
    iteration: int
    evaluation_id: str
    generation_id: str | None = None
    execution_result: ExecutionResult | None = None
    electrical_validation: ElectricalValidationResult | None = None
    measured_validation: MeasuredValidationResult | None = None
    objective_evaluation: ObjectiveEvaluationResult | None = None
    judge_assessment: JudgeAssessment | None = None
    analysis_result: AnalysisResult | None = None
    candidate_record: CandidateRecord | None = None
    # SHA-256 of the produced load_profile.csv; None when no profile exists.
    profile_hash: str | None = None
    # Set when another candidate already produced this exact profile.
    duplicate_profile_of: str | None = None
    hard_gate_passed: bool = False
    evaluation_status: EvaluationStatus = "incomplete"
    objective: ObjectiveSnapshot = Field(default_factory=ObjectiveSnapshot)
    warnings: list[str] = Field(default_factory=list)
    created_at: str


class CandidateGenerationRecord(_StrictModel):
    """Provenance for one PCoder call. Generation count is not evaluation count."""

    iteration: int
    candidate_id: str | None = None
    generation_id: str
    status: str
    code_source_candidate_id: str
    analysis_source_candidate_id: str
    source_strategy: str
    # "repair" follows the Analyzer; "variant" asks for another valid profile.
    mode: Literal["repair", "variant"] = "repair"
    candidate_hash: str | None = None
    analysis_id: str | None = None
    repeated_of_candidate_id: str | None = None
    error_reason: str | None = None
    created_at: str


class SuiteDefect(_StrictModel):
    """A test that failed for every evaluated candidate, so the test is suspect."""

    test_id: str
    origin: Literal["test_harness", "assertion"]
    error_type: str | None = None
    message: str = ""
    failed_candidate_ids: list[str] = Field(default_factory=list)


class SuiteRepairRecord(_StrictModel):
    """One request to the Designer to repair its own test suite."""

    repair_index: int
    iteration: int
    previous_design_id: str
    new_design_id: str | None = None
    status: Literal["repaired", "repair_failed"]
    defects: list[SuiteDefect] = Field(default_factory=list)
    reevaluated_candidate_ids: list[str] = Field(default_factory=list)
    error_reason: str | None = None
    created_at: str


class OptimizationResult(_StrictModel):
    run_id: str
    optimization_id: str
    status: OptimizationStatus
    strategy: OptimizationStrategy
    spec_hash: str
    baseline_candidate_id: str = BASELINE_CANDIDATE_ID
    baseline_generation_id: str
    design_id: str
    config: OptimizationConfig
    evaluations: list[CandidateEvaluation] = Field(default_factory=list)
    generations: list[CandidateGenerationRecord] = Field(default_factory=list)
    generated_candidate_ids: list[str] = Field(default_factory=list)
    iterations_completed: int = 0
    stop_reason: StopReason
    valid_candidate_ids: list[str] = Field(default_factory=list)
    # Valid candidates with different load profiles (first of each profile).
    distinct_valid_candidate_ids: list[str] = Field(default_factory=list)
    failed_candidate_ids: list[str] = Field(default_factory=list)
    repeated_candidate_ids: list[str] = Field(default_factory=list)
    suite_repairs: list[SuiteRepairRecord] = Field(default_factory=list)
    # Evaluations replaced after a test-suite repair, kept for audit.
    superseded_evaluations: list[CandidateEvaluation] = Field(default_factory=list)
    candidate_hashes: dict[str, str] = Field(default_factory=dict)
    lineage: dict[str, str] = Field(default_factory=dict)
    model_metadata: dict[str, str] = Field(default_factory=dict)
    total_runtime_seconds: float | None = None
    error_reason: str | None = None
    started_at: str
    completed_at: str
