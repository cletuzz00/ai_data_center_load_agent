"""Ordered ElectricalValidator check registry."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks.capacity import validate_capacity
from engine.validation.checks.data_quality import validate_data_quality
from engine.validation.checks.energy import validate_energy
from engine.validation.checks.facility import validate_facility
from engine.validation.checks.fleet_envelope import validate_fleet_envelope
from engine.validation.checks.gpu import validate_gpu
from engine.validation.checks.it_power import validate_it_power
from engine.validation.checks.plausibility import validate_plausibility
from engine.validation.checks.power_factor import validate_power_factor
from engine.validation.checks.ramp_rate import validate_ramp_rate
from engine.validation.checks.reactive_power import validate_reactive_power
from engine.validation.checks.node import validate_node
from engine.validation.checks.time_axis import validate_time_axis
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult

CheckFn = Callable[
    [pd.DataFrame, DataCenterSpec, ValidationToleranceConfig],
    CheckResult,
]

# Equation checks skipped when data_quality fails hard.
EQUATION_CHECKS: list[CheckFn] = [
    validate_time_axis,
    validate_gpu,
    validate_node,
    validate_it_power,
    validate_fleet_envelope,
    validate_facility,
    validate_capacity,
    validate_plausibility,
    validate_power_factor,
    validate_reactive_power,
    validate_ramp_rate,
    validate_energy,
]

VALIDATION_CHECKS: list[CheckFn] = [validate_data_quality, *EQUATION_CHECKS]

__all__ = [
    "EQUATION_CHECKS",
    "VALIDATION_CHECKS",
    "validate_data_quality",
]
