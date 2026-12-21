"""Node power aggregation checks."""

from __future__ import annotations

import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import (
    as_float64,
    first_mismatch_index,
    safe_stats,
    node_accessory_w,
    violation,
)
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_node(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    if "gpu_power_w" not in frame.columns or "node_power_w" not in frame.columns:
        return CheckResult(check_name="node", passed=True, skipped=True)

    violations = []
    gpu_w = as_float64(frame["gpu_power_w"])
    node_w = as_float64(frame["node_power_w"])
    cpu, mem, other = node_accessory_w(spec, config)
    n_gpus = int(spec.gpus_per_node)
    efficiency = float(spec.psu_efficiency)

    internal = n_gpus * gpu_w + cpu + mem + other
    expected = internal / efficiency
    stats = safe_stats(node_w)
    metrics = {
        "peak_node_power_w": stats["peak"],
        "average_node_power_w": stats["average"],
    }

    mismatch = first_mismatch_index(node_w, expected, rtol=config.rtol, atol=config.atol)
    if mismatch is not None:
        violations.append(
            violation(
                code="NODE_POWER_MISMATCH",
                category="node",
                severity="error",
                message="node_power_w does not match (n_gpus*gpu + accessories)/psu_efficiency",
                observed_value=float(node_w[mismatch]),
                expected_value=float(expected[mismatch]),
                timestamp=float(as_float64(frame["time_seconds"])[mismatch]),
                column="node_power_w",
                tolerance=config.atol,
            )
        )

    return CheckResult(
        check_name="node",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
