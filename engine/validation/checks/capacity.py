"""Site capacity compliance checks. Capacity applies to total_power_mw."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import (
    as_float64,
    peak_index,
    safe_stats,
    total_power_mw_series,
    violation,
)
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_capacity(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    violations = []
    total_mw = total_power_mw_series(frame)
    time_s = as_float64(frame["time_seconds"])
    capacity = float(spec.site_capacity_mw)
    stats = safe_stats(total_mw)
    peak = stats["peak"]
    metrics = {
        "site_capacity_mw": capacity,
        "peak_total_power_mw": peak,
        "average_total_power_mw": stats["average"],
        "minimum_total_power_mw": stats["minimum"],
        "peak_facility_power_mw": peak,
        "average_facility_power_mw": stats["average"],
        "minimum_facility_power_mw": stats["minimum"],
    }
    if peak is not None:
        metrics["capacity_headroom_mw"] = float(capacity - peak)
        metrics["peak_capacity_utilization_percent"] = (
            float(peak / capacity * 100.0) if capacity else None
        )
    else:
        metrics["capacity_headroom_mw"] = None
        metrics["peak_capacity_utilization_percent"] = None

    over = np.isfinite(total_mw) & (total_mw > capacity + config.atol)
    if np.any(over):
        idx = peak_index(np.where(over, total_mw, -np.inf))
        assert idx is not None
        n_violating = int(np.sum(over))
        exceedance = float(total_mw[idx] - capacity)
        pct = float(n_violating / total_mw.size * 100.0)
        message = (
            f"total facility power exceeds site capacity by {exceedance:.6f} MW "
            f"({n_violating} samples, {pct:.2f}%)"
        )
        violations.append(
            violation(
                code="TOTAL_POWER_EXCEEDS_CAPACITY",
                category="capacity",
                severity="critical",
                message=message,
                observed_value=float(total_mw[idx]),
                expected_value=capacity,
                timestamp=float(time_s[idx]),
                column="total_power_mw",
                tolerance=config.atol,
            )
        )
        # Legacy alias used by older callers/tests.
        violations.append(
            violation(
                code="SITE_CAPACITY_EXCEEDED",
                category="capacity",
                severity="critical",
                message=message,
                observed_value=float(total_mw[idx]),
                expected_value=capacity,
                timestamp=float(time_s[idx]),
                column="total_power_mw",
                tolerance=config.atol,
            )
        )
    elif peak is not None and capacity > 0:
        util_pct = peak / capacity * 100.0
        if util_pct >= config.capacity_warning_percent:
            violations.append(
                violation(
                    code="HIGH_CAPACITY_UTILIZATION",
                    category="capacity",
                    severity="warning",
                    message=(
                        f"peak capacity utilization {util_pct:.2f}% "
                        f">= warning threshold {config.capacity_warning_percent}%"
                    ),
                    observed_value=util_pct,
                    expected_value=config.capacity_warning_percent,
                    blocking=False,
                )
            )

    blocking = any(v.blocking for v in violations)
    return CheckResult(
        check_name="capacity",
        passed=not blocking,
        violations=violations,
        metrics=metrics,
    )
