"""Data-quality checks for programmer-contract load profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import REQUIRED_COLUMNS, as_float64, violation
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_data_quality(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    del spec, config
    violations = []
    metrics: dict = {}

    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    for col in missing:
        violations.append(
            violation(
                code="MISSING_REQUIRED_COLUMN",
                category="data_quality",
                severity="critical",
                message=f"missing required column: {col}",
                column=col,
                expected_value=col,
            )
        )
    if missing:
        return CheckResult(check_name="data_quality", passed=False, violations=violations)

    if frame.empty:
        violations.append(
            violation(
                code="MISSING_REQUIRED_COLUMN",
                category="data_quality",
                severity="critical",
                message="load profile is empty",
            )
        )
        return CheckResult(check_name="data_quality", passed=False, violations=violations)

    metrics["number_of_samples"] = int(len(frame))

    for col in REQUIRED_COLUMNS:
        values = as_float64(frame[col])
        if np.isnan(values).any():
            violations.append(
                violation(
                    code="NAN_DETECTED",
                    category="data_quality",
                    severity="critical",
                    message=f"NaN detected in column {col}",
                    column=col,
                )
            )
        if np.isinf(values).any():
            violations.append(
                violation(
                    code="INFINITE_VALUE",
                    category="data_quality",
                    severity="critical",
                    message=f"infinite value detected in column {col}",
                    column=col,
                )
            )

    time_s = as_float64(frame["time_seconds"])
    if time_s.size >= 2:
        if np.any(time_s[1:] < time_s[:-1]):
            violations.append(
                violation(
                    code="NON_MONOTONIC_TIME",
                    category="time_axis",
                    severity="critical",
                    message="timestamps are not monotonically increasing",
                    column="time_seconds",
                )
            )
        if len(np.unique(time_s[np.isfinite(time_s)])) != np.isfinite(time_s).sum():
            violations.append(
                violation(
                    code="NON_MONOTONIC_TIME",
                    category="time_axis",
                    severity="error",
                    message="duplicate timestamps detected",
                    column="time_seconds",
                )
            )

    passed = not any(v.blocking for v in violations)
    return CheckResult(
        check_name="data_quality",
        passed=passed and len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
