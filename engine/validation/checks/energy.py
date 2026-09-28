"""Energy metrics via rectangular integration. Informational."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import as_float64, total_power_mw_series
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_energy(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    """Rectangular energy: sum(P_mw) * (dt_hours). Uses observed median timestep."""
    del config
    total = total_power_mw_series(frame)
    it_mw = as_float64(frame["it_power_mw"])
    cooling = as_float64(frame["cooling_power_mw"])
    auxiliary = as_float64(frame["auxiliary_power_mw"])
    time_s = as_float64(frame["time_seconds"])

    if time_s.size >= 2:
        dt_s = float(np.median(np.diff(time_s)))
    else:
        dt_s = float(spec.timestep_seconds or 0)
    dt_h = dt_s / 3600.0

    metrics = {
        "timestep_seconds_observed": dt_s,
        "total_energy_mwh": float(np.nansum(total) * dt_h),
        "facility_energy_mwh": float(np.nansum(total) * dt_h),
        "it_energy_mwh": float(np.nansum(it_mw) * dt_h),
        "cooling_energy_mwh": float(np.nansum(cooling) * dt_h),
        "auxiliary_energy_mwh": float(np.nansum(auxiliary) * dt_h),
    }
    if "reactive_power_mvar" in frame.columns:
        reactive = as_float64(frame["reactive_power_mvar"])
        metrics["reactive_energy_mvarh"] = float(np.nansum(reactive) * dt_h)

    return CheckResult(
        check_name="energy",
        passed=True,
        metrics=metrics,
    )
