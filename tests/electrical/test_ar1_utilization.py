"""Tests for persistent AR(1) utilization helper."""

from __future__ import annotations

import numpy as np

from engine.electrical.workload import generate_ar1_utilization


def test_ar1_is_deterministic_for_seed() -> None:
    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)
    a = generate_ar1_utilization(
        200, low=0.3, high=0.9, timestep_seconds=30.0, rng=rng_a, correlation_seconds=1800.0
    )
    b = generate_ar1_utilization(
        200, low=0.3, high=0.9, timestep_seconds=30.0, rng=rng_b, correlation_seconds=1800.0
    )
    np.testing.assert_allclose(a, b)


def test_ar1_clipped_to_band() -> None:
    rng = np.random.default_rng(0)
    series = generate_ar1_utilization(
        5000, low=0.35, high=0.90, timestep_seconds=30.0, rng=rng, correlation_seconds=1800.0
    )
    assert float(series.min()) >= 0.35 - 1e-12
    assert float(series.max()) <= 0.90 + 1e-12


def test_ar1_more_persistent_than_iid() -> None:
    n = 4000
    low, high = 0.35, 0.90
    ar1 = generate_ar1_utilization(
        n,
        low=low,
        high=high,
        timestep_seconds=30.0,
        rng=np.random.default_rng(1),
        correlation_seconds=1800.0,
    )
    iid = np.random.default_rng(1).uniform(low, high, size=n)

    def lag1(x: np.ndarray) -> float:
        return float(np.corrcoef(x[:-1], x[1:])[0, 1])

    assert lag1(ar1) > 0.85
    assert lag1(ar1) > lag1(iid) + 0.4


def test_ar1_empty() -> None:
    out = generate_ar1_utilization(
        0, low=0.0, high=1.0, timestep_seconds=60.0, rng=np.random.default_rng(0)
    )
    assert out.shape == (0,)
