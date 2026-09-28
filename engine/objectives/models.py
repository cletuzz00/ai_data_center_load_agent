"""ObjectiveSpec and ObjectiveEvaluationResult models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ObjectiveProvenance = Literal[
    "user_confirmed",
    "derived",
    "defaulted",
    "proposed",
]

ObjectiveEvaluationStatus = Literal[
    "evaluated",
    "not_applicable",
    "evaluation_error",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ObjectiveSpec(_StrictModel):
    """Desired electrically valid behavior. Separate from DataCenterSpec constraints."""

    target_total_power_mw: float | None = None
    target_capacity_utilization_percent: float | None = None
    target_average_power_mw: float | None = None
    minimize_ramp: bool = False
    match_target_power: bool = True
    field_sources: dict[str, ObjectiveProvenance] = Field(default_factory=dict)

    def has_targets(self) -> bool:
        return any(
            value is not None
            for value in (
                self.target_total_power_mw,
                self.target_capacity_utilization_percent,
                self.target_average_power_mw,
            )
        ) or self.minimize_ramp


class ObjectiveEvaluationResult(_StrictModel):
    run_id: str
    candidate_id: str
    status: ObjectiveEvaluationStatus
    target_total_power_mw: float | None = None
    observed_peak_total_power_mw: float | None = None
    target_error_mw: float | None = None
    target_error_percent: float | None = None
    target_average_power_mw: float | None = None
    observed_average_power_mw: float | None = None
    capacity_utilization_percent: float | None = None
    peak_ramp_mw_per_min: float | None = None
    objective_metrics: dict[str, float] = Field(default_factory=dict)
    objective_score: float | None = None
    notes: list[str] = Field(default_factory=list)
    error_reason: str | None = None
    created_at: str
