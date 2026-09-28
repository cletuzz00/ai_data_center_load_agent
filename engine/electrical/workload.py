"""Seeded GPU utilization and timestamp generation."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from engine.electrical.schema import TimeConfig, WorkloadConfig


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
