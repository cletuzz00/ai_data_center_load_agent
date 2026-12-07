"""Pydantic models for progressive datacenter requirements."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


WorkloadType = Literal["training", "inference", "mixed", "synthetic"]
ArrivalPattern = Literal["poisson", "batch", "periodic", "steady", "burst"]
AssumptionStatus = Literal["proposed", "accepted", "rejected"]
AgentStatus = Literal["needs_clarification", "ready_for_programming"]
CommunicatorDecision = Literal["no_questions", "needs_clarification"]


class JobClass(_StrictModel):
    """One class of jobs in a structured workload description."""

    name: str
    # Fraction of GPUs this class occupies when running, in (0, 1].
    gpu_share: float
    # Typical GPU utilization while a job of this class is running, in [0, 1].
    utilization_while_running: float
    # Mean job duration in seconds.
    mean_duration_seconds: float
    arrival_pattern: ArrivalPattern = "poisson"
    # Optional jobs per hour; used for poisson/burst arrival intensity.
    arrival_rate_per_hour: float | None = None

    @field_validator("gpu_share", "utilization_while_running")
    @classmethod
    def _unit_interval(cls, value: float) -> float:
        if value < 0.0 or value > 1.0:
            raise ValueError("must be in [0, 1]")
        return value


class DailyCycle(_StrictModel):
    """Optional diurnal modulation of arrival intensity."""

    peak_hour_local: int = 14
    peak_multiplier: float = 1.0
    trough_multiplier: float = 1.0


class WorkloadModel(_StrictModel):
    """Optional scheduling description for persisted specs and programmatic callers.

    When absent, generators fall back to the coarse workload_type enum.
    """

    job_classes: list[JobClass] = Field(default_factory=list)
    idle_floor_utilization: float = 0.0
    daily_cycle: DailyCycle | None = None
    notes: list[str] = Field(default_factory=list)

    @field_validator("idle_floor_utilization")
    @classmethod
    def _idle_bounds(cls, value: float) -> float:
        if not (0.0 <= value <= 1.0):
            raise ValueError("idle_floor_utilization must be in [0, 1]")
        return value


class DataCenterSpec(_StrictModel):
    """Progressively filled specification. Types only; readiness is separate."""

    project_name: str | None = None
    site_capacity_mw: float | None = None
    number_of_nodes: int | None = None
    gpus_per_node: int | None = None
    gpu_model: str | None = None
    gpu_idle_w: float | None = None
    gpu_max_w: float | None = None
    cpu_power_w: float | None = None
    memory_power_w: float | None = None
    other_node_power_w: float | None = None
    psu_efficiency: float | None = None
    pue: float | None = None
    power_factor: float | None = None
    cooling_fraction_of_overhead: float | None = None
    workload_type: WorkloadType | None = None
    workload_model: WorkloadModel | None = None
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
        "number_of_nodes",
        "gpus_per_node",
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
        "other_node_power_w",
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
