"""Workload generation tests."""

from __future__ import annotations

import numpy as np

from engine.electrical.schema import TimeConfig, WorkloadConfig
from engine.electrical.workload import generate_timestamps, generate_utilization, n_steps


def test_constant_utilization_is_exact() -> None:
    workload = WorkloadConfig(seed=7, mode="constant", utilization=0.4)
    series = generate_utilization(workload, step_count=16)
    assert series.dtype == np.float64
    np.testing.assert_array_equal(series, np.full(16, 0.4))


def test_same_seed_is_identical() -> None:
    workload = WorkloadConfig(
        seed=42,
        mode="uniform",
        utilization_min=0.1,
        utilization_max=0.9,
    )
    first = generate_utilization(workload, step_count=32)
    second = generate_utilization(workload, step_count=32)
    np.testing.assert_array_equal(first, second)


def test_different_seed_changes_uniform_series() -> None:
    first = generate_utilization(
        WorkloadConfig(seed=1, mode="uniform", utilization_min=0.0, utilization_max=1.0),
        step_count=32,
    )
    second = generate_utilization(
        WorkloadConfig(seed=2, mode="uniform", utilization_min=0.0, utilization_max=1.0),
        step_count=32,
    )
    assert not np.array_equal(first, second)


def test_different_seed_changes_held_series() -> None:
    first = generate_utilization(
        WorkloadConfig(
            seed=1,
            mode="held",
            utilization_min=0.0,
            utilization_max=1.0,
            hold_steps=4,
        ),
        step_count=32,
    )
    second = generate_utilization(
        WorkloadConfig(
            seed=2,
            mode="held",
            utilization_min=0.0,
            utilization_max=1.0,
            hold_steps=4,
        ),
        step_count=32,
    )
    assert not np.array_equal(first, second)


def test_utilization_stays_in_unit_interval() -> None:
    series = generate_utilization(
        WorkloadConfig(seed=99, mode="uniform", utilization_min=0.2, utilization_max=0.8),
        step_count=64,
    )
    assert np.all(series >= 0.2)
    assert np.all(series <= 0.8)


def test_held_series_is_piecewise_constant() -> None:
    hold_steps = 5
    series = generate_utilization(
        WorkloadConfig(
            seed=3,
            mode="held",
            utilization_min=0.1,
            utilization_max=0.9,
            hold_steps=hold_steps,
        ),
        step_count=23,
    )
    for start in range(0, 23, hold_steps):
        chunk = series[start : start + hold_steps]
        np.testing.assert_array_equal(chunk, np.full(len(chunk), chunk[0]))


def test_timestamps_match_step_count() -> None:
    time = TimeConfig(duration_s=10.0, timestep_s=2.0, start="2026-01-01T00:00:00Z")
    assert n_steps(time) == 5
    stamps = generate_timestamps(time)
    assert stamps.shape == (5,)
    assert stamps.dtype == np.dtype("datetime64[ns]")
    assert stamps[1] - stamps[0] == np.timedelta64(2, "s")
