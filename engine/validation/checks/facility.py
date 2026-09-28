"""Facility total power, PUE, and cooling/auxiliary overhead checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks._helpers import (
    as_float64,
    first_mismatch_index,
    resolve_cooling_fraction,
    safe_stats,
    total_power_mw_series,
    violation,
)
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult


def validate_facility(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> CheckResult:
    violations = []
    it_mw = as_float64(frame["it_power_mw"])
    total_mw = total_power_mw_series(frame)
    cooling_mw = as_float64(frame["cooling_power_mw"])
    auxiliary_mw = as_float64(frame["auxiliary_power_mw"])
    pue = float(spec.pue) if spec.pue is not None else float("nan")
    time_s = as_float64(frame["time_seconds"])

    try:
        cooling_fraction = resolve_cooling_fraction(spec)
    except ValueError as exc:
        violations.append(
            violation(
                code="INVALID_OVERHEAD_CONFIGURATION",
                category="facility",
                severity="critical",
                message=str(exc),
                observed_value=spec.cooling_fraction_of_overhead,
            )
        )
        cooling_fraction = None

    if not np.isfinite(pue) or pue < 1.0:
        violations.append(
            violation(
                code="INVALID_PUE",
                category="pue",
                severity="critical",
                message="spec.pue must be >= 1",
                observed_value=None if not np.isfinite(pue) else pue,
                expected_value=">= 1",
            )
        )

    for name, series, code in (
        ("it_power_mw", it_mw, "NEGATIVE_IT_POWER"),
        ("cooling_power_mw", cooling_mw, "NEGATIVE_COOLING_POWER"),
        ("auxiliary_power_mw", auxiliary_mw, "NEGATIVE_AUXILIARY_POWER"),
        ("total_power_mw", total_mw, "NEGATIVE_ACTIVE_POWER"),
    ):
        if np.any(np.isfinite(series) & (series < -config.atol)):
            idx = int(np.flatnonzero(series < -config.atol)[0])
            violations.append(
                violation(
                    code=code,
                    category="facility",
                    severity="error",
                    message=f"{name} must be >= 0",
                    observed_value=float(series[idx]),
                    expected_value=">= 0",
                    timestamp=float(time_s[idx]),
                    column=name,
                )
            )

    expected_sum = it_mw + cooling_mw + auxiliary_mw
    mismatch = first_mismatch_index(
        total_mw, expected_sum, rtol=config.rtol, atol=config.atol
    )
    if mismatch is not None:
        violations.append(
            violation(
                code="TOTAL_POWER_MISMATCH",
                category="facility",
                severity="error",
                message=(
                    "total_power_mw does not equal "
                    "it_power_mw + cooling_power_mw + auxiliary_power_mw"
                ),
                observed_value=float(total_mw[mismatch]),
                expected_value=float(expected_sum[mismatch]),
                timestamp=float(time_s[mismatch]),
                column="total_power_mw",
                tolerance=config.atol,
            )
        )

    expected_pue_total = it_mw * pue if np.isfinite(pue) else None
    if expected_pue_total is not None:
        pue_mismatch = first_mismatch_index(
            total_mw, expected_pue_total, rtol=config.rtol, atol=config.atol
        )
        if pue_mismatch is not None:
            violations.append(
                violation(
                    code="PUE_TOTAL_POWER_MISMATCH",
                    category="pue",
                    severity="error",
                    message="total_power_mw does not match it_power_mw * pue",
                    observed_value=float(total_mw[pue_mismatch]),
                    expected_value=float(expected_pue_total[pue_mismatch]),
                    timestamp=float(time_s[pue_mismatch]),
                    column="total_power_mw",
                    tolerance=config.atol,
                )
            )

    if cooling_fraction is not None and np.isfinite(pue):
        overhead = total_mw - it_mw
        expected_cooling = overhead * cooling_fraction
        expected_aux = overhead * (1.0 - cooling_fraction)
        cool_mismatch = first_mismatch_index(
            cooling_mw, expected_cooling, rtol=config.rtol, atol=config.atol
        )
        if cool_mismatch is not None:
            violations.append(
                violation(
                    code="COOLING_POWER_MISMATCH",
                    category="facility",
                    severity="error",
                    message=(
                        "cooling_power_mw does not match "
                        "(total_power_mw - it_power_mw) * cooling_fraction_of_overhead"
                    ),
                    observed_value=float(cooling_mw[cool_mismatch]),
                    expected_value=float(expected_cooling[cool_mismatch]),
                    timestamp=float(time_s[cool_mismatch]),
                    column="cooling_power_mw",
                    tolerance=config.atol,
                )
            )
        aux_mismatch = first_mismatch_index(
            auxiliary_mw, expected_aux, rtol=config.rtol, atol=config.atol
        )
        if aux_mismatch is not None:
            violations.append(
                violation(
                    code="AUXILIARY_POWER_MISMATCH",
                    category="facility",
                    severity="error",
                    message=(
                        "auxiliary_power_mw does not match "
                        "(total_power_mw - it_power_mw) * (1 - cooling_fraction_of_overhead)"
                    ),
                    observed_value=float(auxiliary_mw[aux_mismatch]),
                    expected_value=float(expected_aux[aux_mismatch]),
                    timestamp=float(time_s[aux_mismatch]),
                    column="auxiliary_power_mw",
                    tolerance=config.atol,
                )
            )
        if cool_mismatch is not None or aux_mismatch is not None:
            violations.append(
                violation(
                    code="OVERHEAD_SPLIT_MISMATCH",
                    category="facility",
                    severity="error",
                    message="cooling/auxiliary overhead split does not reconcile",
                    observed_value=cooling_fraction,
                )
            )

    if np.isfinite(pue) and pue >= 1.0:
        mask = np.isfinite(total_mw) & np.isfinite(it_mw)
        if np.any(total_mw[mask] + config.atol < it_mw[mask]):
            idx = int(np.flatnonzero(total_mw + config.atol < it_mw)[0])
            violations.append(
                violation(
                    code="FACILITY_POWER_BELOW_IT_POWER",
                    category="facility",
                    severity="error",
                    message="total_power_mw is below it_power_mw while pue >= 1",
                    observed_value=float(total_mw[idx]),
                    expected_value=float(it_mw[idx]),
                    timestamp=float(time_s[idx]),
                    column="total_power_mw",
                )
            )

    total_stats = safe_stats(total_mw)
    it_stats = safe_stats(it_mw)
    cool_stats = safe_stats(cooling_mw)
    aux_stats = safe_stats(auxiliary_mw)
    metrics = {
        "peak_total_power_mw": total_stats["peak"],
        "average_total_power_mw": total_stats["average"],
        "minimum_total_power_mw": total_stats["minimum"],
        # Backward-compatible aliases used by older consumers.
        "peak_facility_power_mw": total_stats["peak"],
        "average_facility_power_mw": total_stats["average"],
        "minimum_facility_power_mw": total_stats["minimum"],
        "peak_it_power_mw": it_stats["peak"],
        "average_it_power_mw": it_stats["average"],
        "minimum_it_power_mw": it_stats["minimum"],
        "peak_cooling_power_mw": cool_stats["peak"],
        "average_cooling_power_mw": cool_stats["average"],
        "peak_auxiliary_power_mw": aux_stats["peak"],
        "average_auxiliary_power_mw": aux_stats["average"],
    }

    safe = np.isfinite(it_mw) & np.isfinite(total_mw) & (np.abs(it_mw) > config.atol)
    if np.any(safe):
        observed_pue = total_mw[safe] / it_mw[safe]
        avg_pue = float(np.mean(observed_pue))
        metrics["average_pue_observed"] = avg_pue
        if np.isfinite(pue) and not np.isclose(
            avg_pue, pue, rtol=config.rtol, atol=config.atol
        ):
            violations.append(
                violation(
                    code="PUE_MISMATCH",
                    category="pue",
                    severity="error",
                    message="average observed PUE does not match spec.pue",
                    observed_value=avg_pue,
                    expected_value=pue,
                    tolerance=config.atol,
                )
            )

    return CheckResult(
        check_name="facility",
        passed=len(violations) == 0,
        violations=violations,
        metrics=metrics,
    )
