"""Pydantic models for progressive datacenter requirements."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


WorkloadType = Literal["training", "inference", "mixed", "synthetic"]
AssumptionStatus = Literal["proposed", "accepted", "rejected"]
AgentStatus = Literal["needs_clarification", "ready_for_programming"]
CommunicatorDecision = Literal["no_questions", "needs_clarification"]


class DataCenterSpec(_StrictModel):
    """Progressively filled specification. Types only; readiness is separate."""

    project_name: str | None = None
    site_capacity_mw: float | None = None
    number_of_servers: int | None = None
    gpus_per_server: int | None = None
    gpu_model: str | None = None
    gpu_idle_w: float | None = None
    gpu_max_w: float | None = None
    cpu_power_w: float | None = None
    memory_power_w: float | None = None
    other_server_power_w: float | None = None
    psu_efficiency: float | None = None
    pue: float | None = None
    power_factor: float | None = None
    cooling_fraction_of_overhead: float | None = None
    workload_type: WorkloadType | None = None
    duration_hours: float | None = None
    timestep_seconds: int | None = None
    max_ramp_mw_per_min: float | None = None
    random_seed: int | None = None

    @field_validator("cooling_fraction_of_overhead")
    @classmethod
    def _cooling_fraction_bounds(cls, value: float | None) -> float | None:
        if value is None:
            return value
        if not (0.0 <= value <= 1.0):
            raise ValueError("cooling_fraction_of_overhead must be in [0, 1]")
        return value

    @property
    def auxiliary_fraction_of_overhead(self) -> float | None:
        if self.cooling_fraction_of_overhead is None:
            return None
        return 1.0 - self.cooling_fraction_of_overhead


SPEC_FIELD_NAMES = tuple(DataCenterSpec.model_fields.keys())

SPEC_INT_FIELDS = frozenset(
    {
        "number_of_servers",
        "gpus_per_server",
        "timestep_seconds",
        "random_seed",
    }
)
SPEC_FLOAT_FIELDS = frozenset(
    {
        "site_capacity_mw",
        "gpu_idle_w",
        "gpu_max_w",
        "cpu_power_w",
        "memory_power_w",
        "other_server_power_w",
        "psu_efficiency",
        "pue",
        "power_factor",
        "cooling_fraction_of_overhead",
        "duration_hours",
        "max_ramp_mw_per_min",
    }
)
SPEC_STR_FIELDS = frozenset({"project_name", "gpu_model"})
WORKLOAD_TYPES = frozenset({"training", "inference", "mixed", "synthetic"})


class Assumption(_StrictModel):
    field: str
    proposed_value: Any = None
    reason: str
    status: AssumptionStatus = "proposed"


class RequirementsExtraction(_OpenModel):
    extracted_fields: dict[str, Any] = Field(default_factory=dict)
    ambiguities: list[str] = Field(default_factory=list)
    possible_conflicts: list[str] = Field(default_factory=list)
    proposed_assumptions: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CommunicatorReview(_OpenModel):
    """HumanEvalComm-style review after the deterministic checklist passes."""

    decision: CommunicatorDecision = "no_questions"
    questions: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class ReadinessResult(_StrictModel):
    ready: bool
    missing_fields: list[str] = Field(default_factory=list)
    invalid_fields: list[str] = Field(default_factory=list)
    conflicting_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)


class RequirementsState(_StrictModel):
    run_id: str
    original_user_request: str = ""
    latest_user_message: str = ""
    spec: DataCenterSpec = Field(default_factory=DataCenterSpec)
    missing_fields: list[str] = Field(default_factory=list)
    invalid_fields: list[str] = Field(default_factory=list)
    conflicting_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    ready_for_programming: bool = False
    revision_number: int = 0
    created_at: str
    updated_at: str
    field_sources: dict[str, str] = Field(default_factory=dict)


class RequirementsAgentResult(_StrictModel):
    status: AgentStatus
    state: RequirementsState
    questions: list[str] = Field(default_factory=list)
    spec: DataCenterSpec | None = None
