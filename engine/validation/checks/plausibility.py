"""Spec-driven plausibility checks (not Frontier). Blocking per config."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.feasibility.checker import power_envelope
from engine.validation.checks._helpers import as_float64, total_power_mw_series, violation
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import CheckResult
from engine.validation.plausibility_config import (
    PlausibilityConfig,
    load_plausibility_config,
)

_EPS = 1e-12


def validate_plausibility(
    frame: pd.DataFrame,
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
    *,
    plausibility: PlausibilityConfig | None = None,
) -> CheckResult:
    """Reject constant / noise / off-band profiles relative to the user spec."""
    del config  # tolerances come from plausibility.yaml
    cfg = plausibility or load_plausibility_config()
    total = total_power_mw_series(frame)
    time_s = as_float64(frame["time_seconds"])
    violations = []
    metrics: dict = {"plausibility_provenance": cfg.provenance}

    if total.size < 2:
        return CheckResult(
            check_name="plausibility",
            passed=True,
            skipped=True,
            metrics=metrics,
        )

    mean = float(np.mean(total))
    std = float(np.std(total))
    peak = float(np.max(total))
    cv = std / max(abs(mean), _EPS)
    load_factor = mean / max(peak, _EPS)
    metrics.update(
        {
            "total_cv": cv,
            "load_factor": load_factor,
            "peak_total_mw": peak,
            "mean_total_mw": mean,
        }
    )

    if cv < cfg.min_total_cv:
        violations.append(
            violation(
                code="PROFILE_CONSTANT",
                category="data_quality",
                severity="error",
                message=(
                    f"total_power_mw is nearly constant (cv={cv:.4g} "
                    f"< {cfg.min_total_cv})"
                ),
                observed_value=cv,
                expected_value=f">= {cfg.min_total_cv}",
                column="total_power_mw",
                blocking=cfg.blocking,
            )
        )

    if "gpu_utilization" in frame.columns:
        util = as_float64(frame["gpu_utilization"])
        util_std = float(np.std(util[np.isfinite(util)])) if util.size else 0.0
        metrics["utilization_std"] = util_std
        if util_std < cfg.min_utilization_std:
            violations.append(
                violation(
                    code="UTILIZATION_TOO_FLAT",
                    category="gpu",
                    severity="error",
                    message=(
                        f"gpu_utilization std={util_std:.4g} "
                        f"< {cfg.min_utilization_std}"
                    ),
                    observed_value=util_std,
                    expected_value=f">= {cfg.min_utilization_std}",
                    column="gpu_utilization",
                    blocking=cfg.blocking,
                )
            )
        mean_util = float(np.mean(util[np.isfinite(util)])) if util.size else None
        metrics["mean_gpu_utilization"] = mean_util
        expected_util = _expected_mean_util(spec)
        if (
            expected_util is not None
            and mean_util is not None
            and abs(mean_util - expected_util) > cfg.workload_mean_util_tolerance
        ):
            violations.append(
                violation(
                    code="WORKLOAD_MEAN_UTIL_MISMATCH",
                    category="gpu",
                    severity="error",
                    message=(
                        f"mean gpu_utilization {mean_util:.3f} differs from "
                        f"workload_model expectation {expected_util:.3f} by more "
                        f"than {cfg.workload_mean_util_tolerance}"
                    ),
                    observed_value=mean_util,
                    expected_value=expected_util,
                    column="gpu_utilization",
                    blocking=cfg.blocking,
                )
            )

    workload = spec.workload_type or "synthetic"
    band = cfg.load_factor.get(workload)
    if band is not None and not (band.min <= load_factor <= band.max):
        violations.append(
            violation(
                code="LOAD_FACTOR_OUT_OF_RANGE",
                category="facility",
                severity="error",
                message=(
                    f"load_factor {load_factor:.3f} outside [{band.min}, {band.max}] "
                    f"for workload_type={workload}"
                ),
                observed_value=load_factor,
                expected_value=f"[{band.min}, {band.max}]",
                column="total_power_mw",
                blocking=cfg.blocking,
            )
        )

    if spec.site_capacity_mw and spec.site_capacity_mw > 0:
        capacity = float(spec.site_capacity_mw)
        pinned = np.isfinite(total) & (total >= capacity * 0.999)
        pin_frac = float(np.mean(pinned)) if total.size else 0.0
        metrics["capacity_pin_fraction"] = pin_frac
        if pin_frac >= cfg.max_capacity_pin_fraction:
            violations.append(
                violation(
                    code="CAPACITY_PINNED",
                    category="capacity",
                    severity="error",
                    message=(
                        f"{pin_frac:.1%} of samples are pinned at site capacity"
                    ),
                    observed_value=pin_frac,
                    expected_value=f"< {cfg.max_capacity_pin_fraction}",
                    column="total_power_mw",
                    blocking=cfg.blocking,
                )
            )

    lag1 = _lag1_autocorr(total)
    metrics["lag1_autocorr"] = lag1
    if lag1 is not None and lag1 < cfg.min_lag1_autocorr:
        violations.append(
            violation(
                code="PROFILE_WHITE_NOISE",
                category="data_quality",
                severity="error",
                message=(
                    f"lag-1 autocorrelation {lag1:.3f} < {cfg.min_lag1_autocorr} "
                    "(profile looks like white noise)"
                ),
                observed_value=lag1,
                expected_value=f">= {cfg.min_lag1_autocorr}",
                column="total_power_mw",
                blocking=cfg.blocking,
            )
        )

    ramp_frac = _ramp_fraction(total, time_s, spec)
    metrics["ramp_fraction_of_dynamic_range"] = ramp_frac
    if ramp_frac is not None and not (
        cfg.min_ramp_fraction_of_dynamic_range
        <= ramp_frac
        <= cfg.max_ramp_fraction_of_dynamic_range
    ):
        violations.append(
            violation(
                code="RAMP_FRACTION_OUT_OF_RANGE",
                category="ramp_rate",
                severity="error",
                message=(
                    f"peak ramp / fleet dynamic range = {ramp_frac:.4g} outside "
                    f"[{cfg.min_ramp_fraction_of_dynamic_range}, "
                    f"{cfg.max_ramp_fraction_of_dynamic_range}]"
                ),
                observed_value=ramp_frac,
                expected_value=(
                    f"[{cfg.min_ramp_fraction_of_dynamic_range}, "
                    f"{cfg.max_ramp_fraction_of_dynamic_range}]"
                ),
                column="total_power_mw",
                blocking=cfg.blocking,
            )
        )

    metrics["plausibility_margin"] = _plausibility_margin(metrics, cfg, workload)
    if metrics.get("mean_gpu_utilization") is not None:
        expected_util = _expected_mean_util(spec)
        if expected_util is not None:
            metrics["workload_fit_error"] = abs(
                float(metrics["mean_gpu_utilization"]) - expected_util
            )
        else:
            metrics["workload_fit_error"] = 0.0
    else:
        metrics["workload_fit_error"] = None

    blocking_hit = any(v.blocking for v in violations)
    return CheckResult(
        check_name="plausibility",
        passed=not blocking_hit,
        violations=violations,
        metrics=metrics,
    )


def _plausibility_margin(
    metrics: dict,
    cfg: PlausibilityConfig,
    workload: str,
) -> float:
    """Higher is better: headroom inside configured bands (0 if on/over a limit)."""
    margins: list[float] = []
    cv = metrics.get("total_cv")
    if isinstance(cv, (int, float)):
        margins.append(float(cv) - cfg.min_total_cv)
    util_std = metrics.get("utilization_std")
    if isinstance(util_std, (int, float)):
        margins.append(float(util_std) - cfg.min_utilization_std)
    load_factor = metrics.get("load_factor")
    band = cfg.load_factor.get(workload)
    if isinstance(load_factor, (int, float)) and band is not None:
        margins.append(min(float(load_factor) - band.min, band.max - float(load_factor)))
    lag1 = metrics.get("lag1_autocorr")
    if isinstance(lag1, (int, float)):
        margins.append(float(lag1) - cfg.min_lag1_autocorr)
    pin = metrics.get("capacity_pin_fraction")
    if isinstance(pin, (int, float)):
        margins.append(cfg.max_capacity_pin_fraction - float(pin))
    ramp = metrics.get("ramp_fraction_of_dynamic_range")
    if isinstance(ramp, (int, float)):
        margins.append(
            min(
                float(ramp) - cfg.min_ramp_fraction_of_dynamic_range,
                cfg.max_ramp_fraction_of_dynamic_range - float(ramp),
            )
        )
    if not margins:
        return 0.0
    return float(min(margins))


def _expected_mean_util(spec: DataCenterSpec) -> float | None:
    model = getattr(spec, "workload_model", None)
    if model is None:
        return None
    try:
        from engine.workload.expected import expected_mean_utilization

        return expected_mean_utilization(model)
    except Exception:  # noqa: BLE001
        return None


def _lag1_autocorr(total: np.ndarray) -> float | None:
    if total.size < 3:
        return None
    x0 = total[:-1]
    x1 = total[1:]
    if np.std(x0) < _EPS or np.std(x1) < _EPS:
        return None
    corr = float(np.corrcoef(x0, x1)[0, 1])
    return corr if np.isfinite(corr) else None


def _ramp_fraction(
    total: np.ndarray,
    time_s: np.ndarray,
    spec: DataCenterSpec,
) -> float | None:
    """Peak |ΔP| per sample as a fraction of the fleet total-power dynamic range.

    Dimensionless (not MW/min): a single-step jump from idle to max is ~1.0.
    """
    del time_s  # step index is the unit; timestep cancels for fraction-of-range
    if total.size < 2:
        return None
    try:
        _min_it, _max_it, min_total, max_total = power_envelope(spec)
    except Exception:  # noqa: BLE001
        return None
    dynamic = max(max_total - min_total, _EPS)
    deltas = np.abs(np.diff(total))
    finite = deltas[np.isfinite(deltas)]
    if finite.size == 0:
        return None
    return float(np.max(finite) / dynamic)
