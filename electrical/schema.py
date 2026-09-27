"""Pydantic configuration models loaded from YAML."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimeConfig(_StrictModel):
    duration_s: float = Field(gt=0)
    timestep_s: float = Field(gt=0)
    start: datetime | None = None

    @model_validator(mode="after")
    def duration_is_integer_steps(self) -> TimeConfig:
        steps = self.duration_s / self.timestep_s
        if abs(steps - round(steps)) > 1e-9:
            raise ValueError("duration_s must be an integer multiple of timestep_s")
        return self


class WorkloadConfig(_StrictModel):
    seed: int
    mode: Literal["constant", "uniform", "held"]
    utilization: float | None = Field(default=None, ge=0.0, le=1.0)
    utilization_min: float | None = Field(default=None, ge=0.0, le=1.0)
    utilization_max: float | None = Field(default=None, ge=0.0, le=1.0)
    hold_steps: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def required_fields_for_mode(self) -> WorkloadConfig:
        if self.mode == "constant":
            if self.utilization is None:
                raise ValueError("utilization is required when mode is 'constant'")
            return self

        if self.utilization_min is None or self.utilization_max is None:
            raise ValueError(
                "utilization_min and utilization_max are required when "
                f"mode is '{self.mode}'"
            )
        if self.utilization_min > self.utilization_max:
            raise ValueError("utilization_min must be <= utilization_max")
        if self.mode == "held" and self.hold_steps is None:
            raise ValueError("hold_steps is required when mode is 'held'")
        return self


class GPUConfig(_StrictModel):
    p_idle_w: float = Field(ge=0)
    p_max_w: float = Field(ge=0)

    @model_validator(mode="after")
    def idle_not_above_max(self) -> GPUConfig:
        if self.p_idle_w > self.p_max_w:
            raise ValueError("p_idle_w must be <= p_max_w")
        return self


class ServerConfig(_StrictModel):
    n_gpus: int = Field(ge=1)
    p_cpu_w: float = Field(ge=0)
    p_memory_w: float = Field(ge=0)
    p_misc_w: float = Field(ge=0)
    psu_efficiency: float = Field(gt=0, le=1)


class FacilityConfig(_StrictModel):
    n_servers: int = Field(ge=1)
    pue: float = Field(ge=1)
    power_factor: float = Field(gt=0, le=1)
    site_capacity_w: float = Field(gt=0)
    cooling_fraction_of_overhead: float = Field(default=0.85, ge=0.0, le=1.0)


class DatacenterConfig(_StrictModel):
    time: TimeConfig
    workload: WorkloadConfig
    gpu: GPUConfig
    server: ServerConfig
    facility: FacilityConfig


def load_datacenter_config(path: Path | str) -> DatacenterConfig:
    """Load and validate a datacenter configuration from YAML."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle)
    if raw is None:
        raise ValueError(f"configuration file is empty: {config_path}")
    return DatacenterConfig.model_validate(raw)
