"""IT power must stay inside the fleet idle-to-max envelope from the spec."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.feasibility.checker import power_envelope
from engine.validation.checks._helpers import as_float64, violation
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_fleet_envelope(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    """Block profiles whose it_power_mw is outside the modeled fleet range."""
    required = (
        "number_of_nodes",
        "gpus_per_node",
        "gpu_idle_w",
        "gpu_max_w",
        "psu_efficiency",
        "pue",
    )
    if any(getattr(spec, name) is None for name in required):
        return CheckResult(
            check_name="fleet_envelope",
            passed=False,
            skipped=True,
            violations=[
                violation(
                    code="VALIDATION_CHECK_ERROR",
                    category="capacity",
                    severity="error",
                    message="fleet envelope requires fleet sizing fields on the spec",
                )
            ],
        )

    try:
        min_it, max_it, _min_total, _max_total = power_envelope(spec)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            check_name="fleet_envelope",
            passed=False,
            violations=[
                violation(
                    code="VALIDATION_CHECK_ERROR",
                    category="capacity",
                    severity="critical",
                    message=f"fleet envelope computation failed: {exc}",
                )
            ],
        )

    it_mw = as_float64(frame["it_power_mw"])
    time_s = as_float64(frame["time_seconds"])
    violations = []
    metrics = {
        "fleet_min_it_mw": float(min_it),
        "fleet_max_it_mw": float(max_it),
        "observed_min_it_mw": float(np.nanmin(it_mw)) if it_mw.size else None,
        "observed_max_it_mw": float(np.nanmax(it_mw)) if it_mw.size else None,
    }

    below = np.isfinite(it_mw) & (it_mw < min_it - config.atol)
    if np.any(below):
        idx = int(np.flatnonzero(below)[0])
        violations.append(
            violation(
                code="IT_POWER_BELOW_FLEET_IDLE",
                category="capacity",
                severity="critical",
                message=(
                    "it_power_mw is below the idle fleet IT power implied by the "
                    "spec (nodes × GPUs × idle / PSU efficiency)"
                ),
                observed_value=float(it_mw[idx]),
                expected_value=float(min_it),
                timestamp=float(time_s[idx]) if time_s.size > idx else None,
                column="it_power_mw",
                tolerance=config.atol,
            )
        )

    above = np.isfinite(it_mw) & (it_mw > max_it + config.atol)
    if np.any(above):
        idx = int(np.flatnonzero(above)[0])
        violations.append(
            violation(
                code="IT_POWER_ABOVE_FLEET_MAX",
                category="capacity",
                severity="critical",
                message=(
                    "it_power_mw exceeds the maximum fleet IT power implied by the "
                    "spec (nodes × GPUs × max / PSU efficiency)"
                ),
                observed_value=float(it_mw[idx]),
                expected_value=float(max_it),
                timestamp=float(time_s[idx]) if time_s.size > idx else None,
                column="it_power_mw",
                tolerance=config.atol,
            )
        )

    return CheckResult(
        check_name="fleet_envelope",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
