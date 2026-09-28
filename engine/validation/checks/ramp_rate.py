"""Ramp-rate checks against optional max_ramp_mw_per_min on total_power_mw."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import as_float64, total_power_mw_series, violation
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_ramp_rate(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    limit = spec.max_ramp_mw_per_min
    if limit is None:
        return CheckResult(
            check_name="ramp_rate",
            passed=True,
            skipped=True,
            metrics={
                "peak_ramp_mw_per_min": None,
                "average_absolute_ramp_mw_per_min": None,
            },
        )

    violations = []
    total = total_power_mw_series(frame)
    time_s = as_float64(frame["time_seconds"])
    metrics: dict = {
        "peak_ramp_mw_per_min": None,
        "average_absolute_ramp_mw_per_min": None,
    }

    if total.size < 2:
        return CheckResult(
            check_name="ramp_rate",
            passed=True,
            violations=violations,
            metrics=metrics,
        )

    deltas_p = np.diff(total)
    deltas_t = np.diff(time_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp_per_min = deltas_p / (deltas_t / 60.0)
    abs_ramp = np.abs(ramp_per_min)
    finite = abs_ramp[np.isfinite(abs_ramp)]
    if finite.size:
        metrics["peak_ramp_mw_per_min"] = float(np.max(finite))
        metrics["average_absolute_ramp_mw_per_min"] = float(np.mean(finite))

    over = np.isfinite(abs_ramp) & (abs_ramp > float(limit) + config.atol)
    if np.any(over):
        idx = int(np.flatnonzero(over)[0])
        violations.append(
            violation(
                code="RAMP_RATE_EXCEEDED",
                category="ramp_rate",
                severity="error",
                message="absolute ramp rate exceeds max_ramp_mw_per_min",
                observed_value=float(abs_ramp[idx]),
                expected_value=float(limit),
                timestamp=float(time_s[idx + 1]),
                column="total_power_mw",
                tolerance=config.atol,
            )
        )

    return CheckResult(
        check_name="ramp_rate",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
