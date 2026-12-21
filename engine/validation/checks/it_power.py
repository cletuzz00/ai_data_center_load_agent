"""IT load aggregation checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import as_float64, first_mismatch_index, safe_stats, violation
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult

WATTS_PER_MW = 1_000_000.0


def validate_it_power(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    if "node_power_w" not in frame.columns:
        # Primary profile still has it_power_mw; equation check needs node watts.
        return CheckResult(check_name="it_power", passed=True, skipped=True)

    violations = []
    node_w = as_float64(frame["node_power_w"])
    it_mw = as_float64(frame["it_power_mw"])
    n_nodes = int(spec.number_of_nodes)
    expected = n_nodes * node_w / WATTS_PER_MW
    stats = safe_stats(it_mw)
    metrics = {
        "peak_it_power_mw": stats["peak"],
        "average_it_power_mw": stats["average"],
        "minimum_it_power_mw": stats["minimum"],
    }

    finite = it_mw[np.isfinite(it_mw)]
    if finite.size and np.any(finite < 0.0):
        idx = int(np.flatnonzero(it_mw < 0.0)[0])
        violations.append(
            violation(
                code="NEGATIVE_ACTIVE_POWER",
                category="it_load",
                severity="critical",
                message="it_power_mw is negative",
                observed_value=float(it_mw[idx]),
                expected_value=">= 0",
                timestamp=float(as_float64(frame["time_seconds"])[idx]),
                column="it_power_mw",
            )
        )

    mismatch = first_mismatch_index(it_mw, expected, rtol=config.rtol, atol=config.atol)
    if mismatch is not None:
        violations.append(
            violation(
                code="IT_POWER_MISMATCH",
                category="it_load",
                severity="error",
                message="it_power_mw does not match number_of_nodes * node_power_w / 1e6",
                observed_value=float(it_mw[mismatch]),
                expected_value=float(expected[mismatch]),
                timestamp=float(as_float64(frame["time_seconds"])[mismatch]),
                column="it_power_mw",
                tolerance=config.atol,
            )
        )

    return CheckResult(
        check_name="it_power",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
