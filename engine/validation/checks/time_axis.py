"""Time-axis validation. Exclusive endpoint: n = round(duration_s/dt)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import as_float64, expected_sample_count, violation
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_time_axis(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    """Validate sample count and constant timestep.

    Convention (exclusive endpoint): expected_samples =
    int(round(duration_hours * 3600 / timestep_seconds)).
    Samples are at k*dt for k = 0 .. n-1; duration itself is not a sample time.
    """
    violations = []
    time_s = as_float64(frame["time_seconds"])
    expected_n = expected_sample_count(spec)
    observed_n = int(time_s.size)
    metrics = {
        "number_of_samples": observed_n,
        "expected_samples": expected_n,
    }

    if abs(observed_n - expected_n) > config.sample_count_tolerance:
        violations.append(
            violation(
                code="INVALID_TIMESTEP",
                category="time_axis",
                severity="error",
                message=(
                    f"sample count {observed_n} != expected {expected_n} "
                    "(exclusive endpoint: n=round(duration_s/dt))"
                ),
                observed_value=float(observed_n),
                expected_value=float(expected_n),
            )
        )

    if observed_n >= 2:
        deltas = np.diff(time_s)
        median_dt = float(np.median(deltas[np.isfinite(deltas)])) if np.any(np.isfinite(deltas)) else float("nan")
        metrics["timestep_seconds_observed"] = median_dt
        if not np.allclose(deltas, deltas[0], rtol=0.0, atol=config.time_atol_seconds):
            violations.append(
                violation(
                    code="INVALID_TIMESTEP",
                    category="time_axis",
                    severity="error",
                    message="timestep is not constant",
                    column="time_seconds",
                    tolerance=config.time_atol_seconds,
                )
            )
        expected_dt = float(spec.timestep_seconds)
        if not np.allclose(deltas, expected_dt, rtol=0.0, atol=config.time_atol_seconds):
            violations.append(
                violation(
                    code="INVALID_TIMESTEP",
                    category="time_axis",
                    severity="error",
                    message="timestep does not match spec.timestep_seconds",
                    observed_value=float(deltas[0]) if deltas.size else None,
                    expected_value=expected_dt,
                    tolerance=config.time_atol_seconds,
                )
            )
        if np.isfinite(median_dt) and observed_n >= 1:
            metrics["profile_duration_hours"] = float((observed_n - 1) * median_dt / 3600.0)
    elif observed_n == 1:
        metrics["timestep_seconds_observed"] = float(spec.timestep_seconds)
        metrics["profile_duration_hours"] = 0.0

    passed = len(violations) == 0
    return CheckResult(
        check_name="time_axis",
        passed=passed,
        violations=violations,
        metrics=metrics,
    )
