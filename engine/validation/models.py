"""Pydantic models for ElectricalValidator results."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ValidationStatus = Literal["passed", "failed", "validation_error"]
ViolationCategory = Literal[
    "data_quality",
    "time_axis",
    "gpu",
    "node",
    "it_load",
    "facility",
    "capacity",
    "power_factor",
    "reactive_power",
    "pue",
    "ramp_rate",
    "energy",
    "contract",
]
ViolationSeverity = Literal["warning", "error", "critical"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValidationViolation(_StrictModel):
    code: str
    category: ViolationCategory
    severity: ViolationSeverity
    message: str
    blocking: bool
    observed_value: float | str | None = None
    expected_value: float | str | None = None
    timestamp: float | None = None
    column: str | None = None
    tolerance: float | None = None


class ElectricalMetrics(_StrictModel):
    peak_gpu_utilization: float | None = None
    average_gpu_utilization: float | None = None
    minimum_gpu_utilization: float | None = None

    peak_gpu_power_w: float | None = None
    average_gpu_power_w: float | None = None

    peak_node_power_w: float | None = None
    average_node_power_w: float | None = None

    peak_it_power_mw: float | None = None
    average_it_power_mw: float | None = None
    minimum_it_power_mw: float | None = None

    peak_total_power_mw: float | None = None
    average_total_power_mw: float | None = None
    minimum_total_power_mw: float | None = None

    # Legacy aliases of total facility power (populated alongside peak_total_*).
    peak_facility_power_mw: float | None = None
    average_facility_power_mw: float | None = None
    minimum_facility_power_mw: float | None = None

    peak_cooling_power_mw: float | None = None
    average_cooling_power_mw: float | None = None
    peak_auxiliary_power_mw: float | None = None
    average_auxiliary_power_mw: float | None = None

    peak_apparent_power_mva: float | None = None
    average_apparent_power_mva: float | None = None

    peak_reactive_power_mvar: float | None = None
    average_reactive_power_mvar: float | None = None

    site_capacity_mw: float | None = None
    capacity_headroom_mw: float | None = None
    peak_capacity_utilization_percent: float | None = None

    average_pue_observed: float | None = None

    peak_ramp_mw_per_min: float | None = None
    average_absolute_ramp_mw_per_min: float | None = None
    p95_abs_ramp_mw_per_min: float | None = None

    total_energy_mwh: float | None = None
    it_energy_mwh: float | None = None
    cooling_energy_mwh: float | None = None
    auxiliary_energy_mwh: float | None = None
    facility_energy_mwh: float | None = None
    reactive_energy_mvarh: float | None = None

    profile_duration_hours: float | None = None
    number_of_samples: int | None = None
    timestep_seconds_observed: float | None = None

    # From plausibility check; used by CandidateSelector ranking.
    plausibility_margin: float | None = None
    workload_fit_error: float | None = None


class CheckResult(_StrictModel):
    check_name: str
    passed: bool
    violations: list[ValidationViolation] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    skipped: bool = False


class ElectricalValidationResult(_StrictModel):
    run_id: str
    validation_id: str
    execution_id: str
    status: ValidationStatus
    spec_hash: str
    passed: bool
    blocking_violations: list[ValidationViolation] = Field(default_factory=list)
    warnings: list[ValidationViolation] = Field(default_factory=list)
    metrics: ElectricalMetrics = Field(default_factory=ElectricalMetrics)
    score: float
    checks_total: int
    checks_passed: int
    checks_failed: int
    validator_version: str
    created_at: str
    baseline_generation_id: str | None = None
    design_id: str | None = None
    baseline_hash: str | None = None
    config_hash: str | None = None
    failed_check_names: list[str] = Field(default_factory=list)
    validation_error_reason: str | None = None
