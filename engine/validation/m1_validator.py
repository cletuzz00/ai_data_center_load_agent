"""Deterministic engineering checks for electrical load profiles.

This module does not call an LLM. Every check is a numeric or temporal
comparison against the generated profile and the configured assumptions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from engine.electrical.load_generator import LOAD_PROFILE_COLUMNS
from engine.electrical.schema import DatacenterConfig

WATTS_PER_MW = 1_000_000.0
VARS_PER_MVAR = 1_000_000.0
RELATIVE_TOLERANCE = 1e-9
ABSOLUTE_TOLERANCE_W = 1e-6

ELECTRICAL_LOAD_COLUMNS = (
    "p_gpu_w",
    "p_server_internal_w",
    "p_server_input_w",
    "p_it_w",
    "p_facility_w",
    "s_facility_va",
    "q_facility_var",
)

NUMERIC_COLUMNS = ("utilization",) + ELECTRICAL_LOAD_COLUMNS


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    failures: list[str]
    warnings: list[str]
    peak_it_mw: float
    average_it_mw: float
    peak_facility_mw: float
    average_facility_mw: float
    peak_reactive_mvar: float


def validate_load_profile(
    frame: pd.DataFrame,
    config: DatacenterConfig,
) -> ValidationResult:
    """Return a structured engineering validation result. No LLM is used."""
    failures: list[str] = []
    warnings: list[str] = []

    _check_required_columns(frame, failures)
    if failures:
        return _result(failures, warnings, frame)

    if frame.empty:
        failures.append("load profile is empty")
        return _result(failures, warnings, frame)

    numeric = {column: _as_float64(frame[column]) for column in NUMERIC_COLUMNS}
    _check_finite(numeric, failures)
    _check_non_negative_loads(numeric, failures)
    _check_utilization_bounds(numeric["utilization"], failures)
    _check_gpu_power_bounds(numeric["p_gpu_w"], config, failures)
    _check_it_power_positive(numeric["p_it_w"], failures)
    _check_facility_at_least_it(numeric["p_facility_w"], numeric["p_it_w"], failures)
    _check_site_capacity(numeric["p_facility_w"], config, failures)
    _check_power_factor(numeric["p_facility_w"], numeric["s_facility_va"], config, failures)
    _check_reactive_non_negative(numeric["q_facility_var"], failures)
    _check_timestamps_and_timestep(frame["timestamp"], config, failures, warnings)
    _check_pue_consistency(numeric["p_facility_w"], numeric["p_it_w"], config, failures)

    return _result(failures, warnings, frame)


def _result(
    failures: list[str],
    warnings: list[str],
    frame: pd.DataFrame,
) -> ValidationResult:
    return ValidationResult(
        passed=len(failures) == 0,
        failures=failures,
        warnings=warnings,
        peak_it_mw=_peak_mw(frame, "p_it_w"),
        average_it_mw=_average_mw(frame, "p_it_w"),
        peak_facility_mw=_peak_mw(frame, "p_facility_w"),
        average_facility_mw=_average_mw(frame, "p_facility_w"),
        peak_reactive_mvar=_peak_mvar(frame, "q_facility_var"),
    )


def _as_float64(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def _finite_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    if column not in frame.columns or frame.empty:
        return np.empty(0, dtype=np.float64)
    values = _as_float64(frame[column])
    return values[np.isfinite(values)]


def _peak_mw(frame: pd.DataFrame, column: str) -> float:
    values = _finite_values(frame, column)
    if values.size == 0:
        return float("nan")
    return float(np.max(values) / WATTS_PER_MW)


def _average_mw(frame: pd.DataFrame, column: str) -> float:
    values = _finite_values(frame, column)
    if values.size == 0:
        return float("nan")
    return float(np.mean(values) / WATTS_PER_MW)


def _peak_mvar(frame: pd.DataFrame, column: str) -> float:
    values = _finite_values(frame, column)
    if values.size == 0:
        return float("nan")
    return float(np.max(values) / VARS_PER_MVAR)


def _check_required_columns(frame: pd.DataFrame, failures: list[str]) -> None:
    missing = [column for column in LOAD_PROFILE_COLUMNS if column not in frame.columns]
    if missing:
        failures.append("missing required columns: " + ", ".join(missing))


def _check_finite(numeric: dict[str, np.ndarray], failures: list[str]) -> None:
    for column, values in numeric.items():
        if np.isnan(values).any():
            failures.append(f"column '{column}' contains NaN values")
        if np.isinf(values).any():
            failures.append(f"column '{column}' contains infinite values")


def _check_non_negative_loads(
    numeric: dict[str, np.ndarray],
    failures: list[str],
) -> None:
    for column in ELECTRICAL_LOAD_COLUMNS:
        values = numeric[column]
        finite = values[np.isfinite(values)]
        if finite.size > 0 and np.any(finite < 0.0):
            failures.append(f"column '{column}' contains negative electrical load")


def _check_utilization_bounds(utilization: np.ndarray, failures: list[str]) -> None:
    finite = utilization[np.isfinite(utilization)]
    if finite.size > 0 and (np.any(finite < 0.0) or np.any(finite > 1.0)):
        failures.append("GPU utilization is outside [0, 1]")


def _check_gpu_power_bounds(
    p_gpu_w: np.ndarray,
    config: DatacenterConfig,
    failures: list[str],
) -> None:
    finite = p_gpu_w[np.isfinite(p_gpu_w)]
    if finite.size == 0:
        return
    below_idle = finite < config.gpu.p_idle_w - ABSOLUTE_TOLERANCE_W
    above_max = finite > config.gpu.p_max_w + ABSOLUTE_TOLERANCE_W
    if np.any(below_idle) or np.any(above_max):
        failures.append("GPU power is outside configured [p_idle_w, p_max_w] bounds")


def _check_it_power_positive(p_it_w: np.ndarray, failures: list[str]) -> None:
    finite = p_it_w[np.isfinite(p_it_w)]
    if finite.size > 0 and np.any(finite <= 0.0):
        failures.append("IT power is not greater than 0")


def _check_facility_at_least_it(
    p_facility_w: np.ndarray,
    p_it_w: np.ndarray,
    failures: list[str],
) -> None:
    mask = np.isfinite(p_facility_w) & np.isfinite(p_it_w)
    if np.any(p_facility_w[mask] + ABSOLUTE_TOLERANCE_W < p_it_w[mask]):
        failures.append("facility power is less than IT power")


def _check_site_capacity(
    p_facility_w: np.ndarray,
    config: DatacenterConfig,
    failures: list[str],
) -> None:
    finite = p_facility_w[np.isfinite(p_facility_w)]
    if finite.size > 0 and np.any(
        finite > config.facility.site_capacity_w + ABSOLUTE_TOLERANCE_W
    ):
        failures.append("facility power exceeds configured site capacity")


def _check_power_factor(
    p_facility_w: np.ndarray,
    s_facility_va: np.ndarray,
    config: DatacenterConfig,
    failures: list[str],
) -> None:
    if not (0.0 <= config.facility.power_factor <= 1.0):
        failures.append("configured power factor is outside [0, 1]")

    mask = np.isfinite(p_facility_w) & np.isfinite(s_facility_va)
    active_w = p_facility_w[mask]
    apparent_va = s_facility_va[mask]
    if active_w.size == 0:
        return
    if np.any(apparent_va <= 0.0):
        failures.append("apparent power is not greater than 0; power factor is undefined")
        return
    with np.errstate(divide="ignore", invalid="ignore"):
        power_factor = active_w / apparent_va
    if np.any(power_factor < 0.0) or np.any(power_factor > 1.0):
        failures.append("power factor is outside [0, 1]")
    if not np.allclose(
        power_factor,
        config.facility.power_factor,
        rtol=RELATIVE_TOLERANCE,
        atol=1e-12,
    ):
        failures.append("computed power factor does not match configured power_factor")


def _check_reactive_non_negative(q_facility_var: np.ndarray, failures: list[str]) -> None:
    finite = q_facility_var[np.isfinite(q_facility_var)]
    if finite.size > 0 and np.any(finite < 0.0):
        failures.append("reactive power is negative")


def _check_timestamps_and_timestep(
    timestamp: pd.Series,
    config: DatacenterConfig,
    failures: list[str],
    warnings: list[str],
) -> None:
    stamps = pd.to_datetime(timestamp, errors="coerce")
    if stamps.isna().any():
        failures.append("timestamps contain invalid or missing values")
        return
    values = stamps.to_numpy(dtype="datetime64[ns]")
    if values.size >= 2 and not np.all(values[1:] > values[:-1]):
        failures.append("timestamps are not strictly increasing")
    if values.size < 2:
        warnings.append(
            "timestep constancy not verified: profile has fewer than 2 samples"
        )
        return
    deltas_s = (values[1:] - values[:-1]) / np.timedelta64(1, "s")
    if not np.allclose(deltas_s, deltas_s[0], rtol=0.0, atol=1e-9):
        failures.append("timestep is not constant")
    if not np.allclose(deltas_s, config.time.timestep_s, rtol=0.0, atol=1e-9):
        failures.append("timestep does not match configured timestep_s")


def _check_pue_consistency(
    p_facility_w: np.ndarray,
    p_it_w: np.ndarray,
    config: DatacenterConfig,
    failures: list[str],
) -> None:
    mask = np.isfinite(p_facility_w) & np.isfinite(p_it_w)
    if mask.sum() == 0:
        return
    expected_facility_w = p_it_w[mask] * config.facility.pue
    if not np.allclose(
        p_facility_w[mask],
        expected_facility_w,
        rtol=RELATIVE_TOLERANCE,
        atol=ABSOLUTE_TOLERANCE_W,
    ):
        failures.append("PUE calculation is not internally consistent")
