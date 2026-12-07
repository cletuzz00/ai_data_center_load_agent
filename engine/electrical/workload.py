"""Seeded GPU utilization and timestamp generation."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from engine.electrical.schema import TimeConfig, WorkloadConfig

_DEFAULT_CORRELATION_SECONDS = 1800.0


def n_steps(time: TimeConfig) -> int:
    """Return the number of samples implied by duration and timestep."""
    return int(round(time.duration_s / time.timestep_s))


def generate_timestamps(time: TimeConfig) -> np.ndarray:
    """Return `n_steps` UTC timestamps as `datetime64[ns]`."""
    start = time.start if time.start is not None else datetime(1970, 1, 1, tzinfo=UTC)
    if start.tzinfo is not None:
        start = start.astimezone(UTC).replace(tzinfo=None)
    start64 = np.datetime64(start, "ns")
    step_ns = np.timedelta64(int(round(time.timestep_s * 1_000_000_000)), "ns")
    count = n_steps(time)
    return start64 + np.arange(count, dtype=np.int64) * step_ns


def generate_ar1_utilization(
    n_steps: int,
    *,
    low: float,
    high: float,
    timestep_seconds: float,
    rng: np.random.Generator,
    correlation_seconds: float | None = None,
) -> np.ndarray:
    """Return a persistent AR(1) utilization series clipped to ``[low, high]``.

    Persistence uses ``rho = exp(-dt / tau)`` so the same correlation time
    behaves consistently across timesteps. Mean reverts to the mid-band.
    """
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    if n_steps == 0:
        return np.empty(0, dtype=np.float64)
    if not (0.0 <= low <= high <= 1.0):
        raise ValueError(f"require 0 <= low <= high <= 1, got low={low}, high={high}")
    dt = float(timestep_seconds)
    if dt <= 0.0:
        raise ValueError(f"timestep_seconds must be > 0, got {dt}")

    tau = (
        float(correlation_seconds)
        if correlation_seconds is not None
        else _default_correlation_seconds()
    )
    if tau <= 0.0:
        return rng.uniform(low, high, size=n_steps).astype(np.float64, copy=False)

    rho = float(np.exp(-dt / tau))
    rho = min(max(rho, 0.0), 1.0 - 1e-12)
    mu = 0.5 * (low + high)
    band = high - low
    target_std = max(band / 6.0, 1e-6)
    sigma_eps = target_std * float(np.sqrt(max(1.0 - rho * rho, 0.0)))

    # x_t - mu = rho * (x_{t-1} - mu) + eps_t
    innovations = sigma_eps * rng.standard_normal(n_steps)
    innovations[0] = float(rng.normal(0.0, target_std))
    deviation = np.empty(n_steps, dtype=np.float64)
    deviation[0] = innovations[0]
    for index in range(1, n_steps):
        deviation[index] = rho * deviation[index - 1] + innovations[index]
    return np.clip(mu + deviation, low, high).astype(np.float64, copy=False)


def _default_correlation_seconds() -> float:
    try:
        from agents.requirements.facility_defaults import (
            default_utilization_correlation_seconds,
        )

        return float(default_utilization_correlation_seconds())
    except (ImportError, OSError, ValueError):
        return _DEFAULT_CORRELATION_SECONDS


def generate_utilization(workload: WorkloadConfig, step_count: int) -> np.ndarray:
    """Return a float64 utilization series in [0, 1] from the seeded RNG."""
    rng = np.random.default_rng(workload.seed)
    if step_count == 0:
        return np.empty(0, dtype=np.float64)

    if workload.mode == "constant":
        assert workload.utilization is not None
        return np.full(step_count, workload.utilization, dtype=np.float64)

    assert workload.utilization_min is not None
    assert workload.utilization_max is not None

    if workload.mode == "uniform":
        return rng.uniform(
            workload.utilization_min,
            workload.utilization_max,
            size=step_count,
        ).astype(np.float64, copy=False)

    assert workload.hold_steps is not None
    level_index = np.arange(step_count, dtype=np.int64) // workload.hold_steps
    n_levels = int(level_index[-1]) + 1
    levels = rng.uniform(
        workload.utilization_min,
        workload.utilization_max,
        size=n_levels,
    )
    return levels[level_index].astype(np.float64, copy=False)
