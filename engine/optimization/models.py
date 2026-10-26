"""Structured Optimization Orchestrator models.

Deterministic coordination records only. No electrical equations, no LLM prompts,
no candidate selection, no combined ranking score.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    "MANUAL_POLICY_STOP",
    "PROVENANCE_ERROR",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OptimizationConfig(_StrictModel):
    """Loop policy. Never hard-coded inside the orchestrator."""

    max_iterations: int = 25
    strategy: OptimizationStrategy = "iterative"
    judge_policy: JudgePolicy = "valid_candidates_only"
    # Legacy bool retained for YAML compatibility; prefer judge_policy.
    run_judge: bool | None = None
    stop_when_valid: bool = False
    stop_when_no_change_needed: bool = True
    stop_on_repeated_candidate: bool = False
    max_consecutive_failures: int = 10
    evaluate_baseline: bool = True
    preserve_all_candidates: bool = True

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

    def resolved_judge_policy(self) -> JudgePolicy:
        if self.run_judge is False:
            return "disabled"
        if self.run_judge is True:
            return "always"
        return self.judge_policy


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
    candidate_hash: str | None = None
    analysis_id: str | None = None
    repeated_of_candidate_id: str | None = None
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
    failed_candidate_ids: list[str] = Field(default_factory=list)
    repeated_candidate_ids: list[str] = Field(default_factory=list)
    candidate_hashes: dict[str, str] = Field(default_factory=dict)
    lineage: dict[str, str] = Field(default_factory=dict)
    model_metadata: dict[str, str] = Field(default_factory=dict)
    total_runtime_seconds: float | None = None
    error_reason: str | None = None
    started_at: str
    completed_at: str
