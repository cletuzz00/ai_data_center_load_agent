"""Reactive power Pythagorean checks (detailed columns)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import (
    as_float64,
    first_mismatch_index,
    safe_stats,
    total_power_mw_series,
    violation,
)
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_reactive_power(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    del spec
    if "reactive_power_mvar" not in frame.columns or "apparent_power_mva" not in frame.columns:
        return CheckResult(check_name="reactive_power", passed=True, skipped=True)

    violations = []
    p = total_power_mw_series(frame)
    s = as_float64(frame["apparent_power_mva"])
    q = as_float64(frame["reactive_power_mvar"])
    expected = np.sqrt(np.maximum(np.square(s) - np.square(p), 0.0))
    stats = safe_stats(q)
    metrics = {
        "peak_reactive_power_mvar": stats["peak"],
        "average_reactive_power_mvar": stats["average"],
    }

    if config.require_non_negative_reactive:
        finite = q[np.isfinite(q)]
        if finite.size and np.any(finite < -config.atol):
            idx = int(np.flatnonzero(q < -config.atol)[0])
            violations.append(
                violation(
                    code="REACTIVE_POWER_MISMATCH",
                    category="reactive_power",
                    severity="error",
                    message="reactive_power_mvar is negative (baseline convention requires >= 0)",
                    observed_value=float(q[idx]),
                    expected_value=">= 0",
                    timestamp=float(as_float64(frame["time_seconds"])[idx]),
                    column="reactive_power_mvar",
                )
            )

    mismatch = first_mismatch_index(q, expected, rtol=config.rtol, atol=config.atol)
    if mismatch is not None:
        violations.append(
            violation(
                code="REACTIVE_POWER_MISMATCH",
                category="reactive_power",
                severity="error",
                message="reactive_power_mvar does not match sqrt(max(S^2 - P^2, 0))",
                observed_value=float(q[mismatch]),
                expected_value=float(expected[mismatch]),
                timestamp=float(as_float64(frame["time_seconds"])[mismatch]),
                column="reactive_power_mvar",
                tolerance=config.atol,
            )
        )

    return CheckResult(
        check_name="reactive_power",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
