"""Ordered ElectricalValidator check registry."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from requirements.schema import DataCenterSpec
from validation.checks.capacity import validate_capacity
from validation.checks.data_quality import validate_data_quality
from validation.checks.energy import validate_energy
from validation.checks.facility import validate_facility
from validation.checks.gpu import validate_gpu
from validation.checks.it_power import validate_it_power
from validation.checks.power_factor import validate_power_factor
from validation.checks.ramp_rate import validate_ramp_rate
from validation.checks.reactive_power import validate_reactive_power
from validation.checks.server import validate_server
from validation.checks.time_axis import validate_time_axis
from validation.config import ValidationToleranceConfig
from validation.models import CheckResult

CheckFn = Callable[
    [pd.DataFrame, DataCenterSpec, ValidationToleranceConfig],
    CheckResult,
]

# Equation checks skipped when data_quality fails hard.
EQUATION_CHECKS: list[CheckFn] = [
    validate_time_axis,
    validate_gpu,
    validate_server,
    validate_it_power,
    validate_facility,
    validate_capacity,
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
