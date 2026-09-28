"""Shared helpers for engineering checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.facility_defaults import default_cooling_fraction_of_overhead
from agents.requirements.schema import DataCenterSpec
from engine.validation.config import ValidationToleranceConfig
from engine.validation.models import ValidationViolation
from engine.validation.policy import BLOCKING_CODES, REQUIRED_PROFILE_COLUMNS


def is_blocking(code: str) -> bool:
    return code in BLOCKING_CODES


def violation(
    *,
    code: str,
    category: str,
    severity: str,
    message: str,
    observed_value: float | str | None = None,
    expected_value: float | str | None = None,
    timestamp: float | None = None,
    column: str | None = None,
    tolerance: float | None = None,
    blocking: bool | None = None,
) -> ValidationViolation:
    block = is_blocking(code) if blocking is None else blocking
    return ValidationViolation(
        code=code,
        category=category,  # type: ignore[arg-type]
        severity=severity,  # type: ignore[arg-type]
        message=message,
        blocking=block,
        observed_value=observed_value,
        expected_value=expected_value,
        timestamp=timestamp,
        column=column,
        tolerance=tolerance,
    )


def as_float64(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def total_power_mw_series(frame: pd.DataFrame) -> np.ndarray:
    """Read total facility power; accept legacy facility_power_mw alias."""
    if "total_power_mw" in frame.columns:
        return as_float64(frame["total_power_mw"])
    if "facility_power_mw" in frame.columns:
        return as_float64(frame["facility_power_mw"])
    raise KeyError("frame missing total_power_mw / facility_power_mw")


def resolve_cooling_fraction(spec: DataCenterSpec) -> float:
    """Return cooling fraction for validation; unset uses documented facility default."""
    if spec.cooling_fraction_of_overhead is None:
        value = float(default_cooling_fraction_of_overhead())
    else:
        value = float(spec.cooling_fraction_of_overhead)
    if not (0.0 <= value <= 1.0):
        raise ValueError(
            f"cooling_fraction_of_overhead must be in [0, 1], got {value}"
        )
    return value


def server_accessory_w(
    spec: DataCenterSpec,
    config: ValidationToleranceConfig,
) -> tuple[float, float, float]:
    if config.null_server_power_defaults_to_zero:
        cpu = float(spec.cpu_power_w) if spec.cpu_power_w is not None else 0.0
        mem = float(spec.memory_power_w) if spec.memory_power_w is not None else 0.0
        other = float(spec.other_server_power_w) if spec.other_server_power_w is not None else 0.0
        return cpu, mem, other
    if (
        spec.cpu_power_w is None
        or spec.memory_power_w is None
        or spec.other_server_power_w is None
    ):
        raise ValueError("server accessory power fields are required when defaults disabled")
    return float(spec.cpu_power_w), float(spec.memory_power_w), float(spec.other_server_power_w)


def expected_sample_count(spec: DataCenterSpec) -> int:
    """Exclusive endpoint: n = round(duration_s / timestep_s). Last sample at (n-1)*dt."""
    duration_s = float(spec.duration_hours) * 3600.0
    return int(round(duration_s / float(spec.timestep_seconds)))


def first_mismatch_index(
    observed: np.ndarray,
    expected: np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> int | None:
    if observed.size == 0:
        return None
    close = np.isclose(observed, expected, rtol=rtol, atol=atol, equal_nan=False)
    if np.all(close):
        return None
    return int(np.flatnonzero(~close)[0])


def peak_index(values: np.ndarray) -> int | None:
    finite = np.isfinite(values)
    if not np.any(finite):
        return None
    masked = np.where(finite, values, -np.inf)
    return int(np.argmax(masked))


def safe_stats(values: np.ndarray) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"peak": None, "average": None, "minimum": None}
    return {
        "peak": float(np.max(finite)),
        "average": float(np.mean(finite)),
        "minimum": float(np.min(finite)),
    }


REQUIRED_COLUMNS = REQUIRED_PROFILE_COLUMNS
