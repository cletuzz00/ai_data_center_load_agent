"""GPU utilization and power-model checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import as_float64, first_mismatch_index, safe_stats, violation
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_gpu(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    if "gpu_utilization" not in frame.columns or "gpu_power_w" not in frame.columns:
        return CheckResult(check_name="gpu", passed=True, skipped=True)

    violations = []
    util = as_float64(frame["gpu_utilization"])
    gpu_w = as_float64(frame["gpu_power_w"])
    idle = float(spec.gpu_idle_w)
    pmax = float(spec.gpu_max_w)

    util_stats = safe_stats(util)
    gpu_stats = safe_stats(gpu_w)
    metrics = {
        "peak_gpu_utilization": util_stats["peak"],
        "average_gpu_utilization": util_stats["average"],
        "minimum_gpu_utilization": util_stats["minimum"],
        "peak_gpu_power_w": gpu_stats["peak"],
        "average_gpu_power_w": gpu_stats["average"],
    }

    finite_util = util[np.isfinite(util)]
    if finite_util.size and (np.any(finite_util < 0.0) or np.any(finite_util > 1.0)):
        idx = int(np.flatnonzero((util < 0.0) | (util > 1.0))[0])
        violations.append(
            violation(
                code="GPU_UTILIZATION_OUT_OF_BOUNDS",
                category="gpu",
                severity="critical",
                message="gpu_utilization outside [0, 1]",
                observed_value=float(util[idx]),
                expected_value="[0, 1]",
                timestamp=float(as_float64(frame["time_seconds"])[idx]),
                column="gpu_utilization",
            )
        )

    finite_gpu = gpu_w[np.isfinite(gpu_w)]
    if finite_gpu.size:
        below = finite_gpu < idle - config.atol
        above = finite_gpu > pmax + config.atol
        if np.any(below):
            idx = int(np.flatnonzero(gpu_w < idle - config.atol)[0])
            violations.append(
                violation(
                    code="GPU_POWER_BELOW_IDLE",
                    category="gpu",
                    severity="error",
                    message="gpu_power_w below gpu_idle_w",
                    observed_value=float(gpu_w[idx]),
                    expected_value=idle,
                    timestamp=float(as_float64(frame["time_seconds"])[idx]),
                    column="gpu_power_w",
                    tolerance=config.atol,
                )
            )
        if np.any(above):
            idx = int(np.flatnonzero(gpu_w > pmax + config.atol)[0])
            violations.append(
                violation(
                    code="GPU_POWER_ABOVE_MAX",
                    category="gpu",
                    severity="error",
                    message="gpu_power_w above gpu_max_w",
                    observed_value=float(gpu_w[idx]),
                    expected_value=pmax,
                    timestamp=float(as_float64(frame["time_seconds"])[idx]),
                    column="gpu_power_w",
                    tolerance=config.atol,
                )
            )

    expected = idle + util * (pmax - idle)
    mismatch = first_mismatch_index(gpu_w, expected, rtol=config.rtol, atol=config.atol)
    if mismatch is not None:
        violations.append(
            violation(
                code="GPU_POWER_MODEL_MISMATCH",
                category="gpu",
                severity="error",
                message="gpu_power_w does not match idle + util*(max-idle)",
                observed_value=float(gpu_w[mismatch]),
                expected_value=float(expected[mismatch]),
                timestamp=float(as_float64(frame["time_seconds"])[mismatch]),
                column="gpu_power_w",
                tolerance=config.atol,
            )
        )

    return CheckResult(
        check_name="gpu",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
