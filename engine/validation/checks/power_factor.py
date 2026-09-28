"""Apparent power / power-factor checks (detailed columns)."""

from __future__ import annotations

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


def validate_power_factor(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    if "apparent_power_mva" not in frame.columns:
        return CheckResult(check_name="power_factor", passed=True, skipped=True)

    violations = []
    pf = float(spec.power_factor)
    total_mw = total_power_mw_series(frame)
    apparent = as_float64(frame["apparent_power_mva"])
    stats = safe_stats(apparent)
    metrics = {
        "peak_apparent_power_mva": stats["peak"],
        "average_apparent_power_mva": stats["average"],
    }

    if not (0.0 < pf <= 1.0):
        violations.append(
            violation(
                code="INVALID_POWER_FACTOR",
                category="power_factor",
                severity="critical",
                message="spec.power_factor must satisfy 0 < power_factor <= 1",
                observed_value=pf,
                expected_value="(0, 1]",
            )
        )
        return CheckResult(
            check_name="power_factor",
            passed=False,
            violations=violations,
            metrics=metrics,
        )

    expected = total_mw / pf
    mismatch = first_mismatch_index(apparent, expected, rtol=config.rtol, atol=config.atol)
    if mismatch is not None:
        violations.append(
            violation(
                code="APPARENT_POWER_MISMATCH",
                category="power_factor",
                severity="error",
                message="apparent_power_mva does not match total_power_mw / power_factor",
                observed_value=float(apparent[mismatch]),
                expected_value=float(expected[mismatch]),
                timestamp=float(as_float64(frame["time_seconds"])[mismatch]),
                column="apparent_power_mva",
                tolerance=config.atol,
            )
        )

    return CheckResult(
        check_name="power_factor",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
