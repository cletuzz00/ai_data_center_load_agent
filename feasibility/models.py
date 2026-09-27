"""FeasibilityChecker models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FeasibilityStatus = Literal[
    "feasible",
    "infeasible",
    "insufficient_information",
    "error",
]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FeasibilityIssue(_StrictModel):
    code: str
    message: str
    blocking: bool = True
    observed_value: float | None = None
    limit_value: float | None = None


class FeasibilityResult(_StrictModel):
    feasible: bool
    status: FeasibilityStatus
    minimum_it_power_mw: float | None = None
    maximum_it_power_mw: float | None = None
    minimum_total_power_mw: float | None = None
    maximum_total_power_mw: float | None = None
    site_capacity_mw: float | None = None
    target_total_power_mw: float | None = None
    issues: list[FeasibilityIssue] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
