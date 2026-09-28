"""GPU power equation tests."""

from __future__ import annotations

import numpy as np

from engine.electrical.gpu import gpu_power_w


def test_idle_at_zero_utilization() -> None:
    power = gpu_power_w(np.array([0.0]), p_idle_w=100.0, p_max_w=700.0)
    np.testing.assert_allclose(power, [100.0])


def test_max_at_full_utilization() -> None:
    power = gpu_power_w(np.array([1.0]), p_idle_w=100.0, p_max_w=700.0)
    np.testing.assert_allclose(power, [700.0])


def test_midpoint_utilization() -> None:
    power = gpu_power_w(np.array([0.5]), p_idle_w=100.0, p_max_w=700.0)
    np.testing.assert_allclose(power, [400.0])


def test_vector_length_preserved() -> None:
    utilization = np.linspace(0.0, 1.0, 11)
    power = gpu_power_w(utilization, p_idle_w=50.0, p_max_w=250.0)
    assert power.shape == utilization.shape
    np.testing.assert_allclose(power, 50.0 + utilization * 200.0)
