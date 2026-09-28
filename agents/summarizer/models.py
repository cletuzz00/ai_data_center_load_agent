"""Structured Summarizer Agent models. Narrative only; metrics stay trusted Python."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PROMPT_VERSION = "summarizer_v1"

SummaryStatus = Literal["completed", "summary_failed"]


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SummaryMetric(_StrictModel):
    name: str
    value: str
    source: str


class SummaryContext(_StrictModel):
    """Authoritative facts extracted before any LLM call."""

    run_id: str
    optimization_id: str
    selection_id: str
    selection_status: str
    spec_hash: str
    specification_summary: dict[str, Any] = Field(default_factory=dict)
    optimization_strategy: str
    optimization_stop_reason: str
    candidates_generated: int = 0
    candidates_evaluated: int = 0
    valid_candidates: list[str] = Field(default_factory=list)
    failed_candidates: list[str] = Field(default_factory=list)
    generated_candidate_ids: list[str] = Field(default_factory=list)
    selected_candidate_id: str | None = None
    selected_candidate_hash: str | None = None
    selected_evaluation_id: str | None = None
    selection_reason: str = ""
    best_diagnostic_candidate_id: str | None = None
    deterministic_validation_passed: bool | None = None
    engineering_validation_status: str = "unavailable"
    electrical_score: float | None = None
    tests_passed: int | None = None
    tests_failed: int | None = None
    execution_status: str | None = None
    peak_facility_power_mw: float | None = None
    average_facility_power_mw: float | None = None
    site_capacity_mw: float | None = None
    capacity_utilization_percent: float | None = None
    capacity_headroom_mw: float | None = None
    peak_ramp_mw_per_min: float | None = None
    total_energy_mwh: float | None = None
    facility_energy_mwh: float | None = None
    important_warnings: list[str] = Field(default_factory=list)
    blocking_violations: list[str] = Field(default_factory=list)
    judge_verdict: str | None = None
    judge_findings: list[str] = Field(default_factory=list)
    comparison_snapshot: list[dict[str, Any]] = Field(default_factory=list)
    important_metrics: list[SummaryMetric] = Field(default_factory=list)
    execution_id: str | None = None
    validation_id: str | None = None
    lineage: dict[str, str] = Field(default_factory=dict)


class SummarizerGeneration(_OpenModel):
    """LLM prose only. No authoritative metrics or candidate IDs."""

    executive_summary: str = ""
    request_summary: str = ""
    optimization_summary: str = ""
    selection_summary: str = ""
    validation_summary: str = ""
    major_improvements: list[str] = Field(default_factory=list)
    remaining_warnings: list[str] = Field(default_factory=list)
    assumptions_and_limitations: list[str] = Field(default_factory=list)
    artifact_description: str = ""


class SummaryResult(_StrictModel):
    run_id: str
    summary_id: str
    status: SummaryStatus
    executive_summary: str = ""
    request_summary: str = ""
    optimization_summary: str = ""
    selection_summary: str = ""
    validation_summary: str = ""
    important_metrics: list[SummaryMetric] = Field(default_factory=list)
    major_improvements: list[str] = Field(default_factory=list)
    remaining_warnings: list[str] = Field(default_factory=list)
    assumptions_and_limitations: list[str] = Field(default_factory=list)
    artifact_description: str = ""
    selected_candidate_id: str | None = None
    selected_candidate_hash: str | None = None
    engineering_validation_status: str = "unavailable"
    deterministic_validation_passed: bool | None = None
    selection_status: str = ""
    authoritative_metrics_source: str = "ElectricalValidationResult"
    narrative_generated_by: str = "SummarizerAgent"
    model_provider: str
    model_name: str
    prompt_version: str = PROMPT_VERSION
    prompt_hash: str | None = None
    context_metadata: dict[str, Any] = Field(default_factory=dict)
    error_reason: str | None = None
    created_at: str
