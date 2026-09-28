"""Server power aggregation checks."""

from __future__ import annotations

import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import (
    as_float64,
    first_mismatch_index,
    safe_stats,
    server_accessory_w,
    violation,
)
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_server(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    if "gpu_power_w" not in frame.columns or "server_power_w" not in frame.columns:
        return CheckResult(check_name="server", passed=True, skipped=True)

    violations = []
    gpu_w = as_float64(frame["gpu_power_w"])
    server_w = as_float64(frame["server_power_w"])
    cpu, mem, other = server_accessory_w(spec, config)
    n_gpus = int(spec.gpus_per_server)
    efficiency = float(spec.psu_efficiency)

    internal = n_gpus * gpu_w + cpu + mem + other
    expected = internal / efficiency
    stats = safe_stats(server_w)
    metrics = {
        "peak_server_power_w": stats["peak"],
        "average_server_power_w": stats["average"],
    }

    mismatch = first_mismatch_index(server_w, expected, rtol=config.rtol, atol=config.atol)
    if mismatch is not None:
        violations.append(
            violation(
                code="SERVER_POWER_MISMATCH",
                category="server",
                severity="error",
                message="server_power_w does not match (n_gpus*gpu + accessories)/psu_efficiency",
                observed_value=float(server_w[mismatch]),
                expected_value=float(expected[mismatch]),
                timestamp=float(as_float64(frame["time_seconds"])[mismatch]),
                column="server_power_w",
                tolerance=config.atol,
            )
        )

    return CheckResult(
        check_name="server",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
