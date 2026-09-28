"""Server power equation tests."""

from __future__ import annotations

import numpy as np

from engine.electrical.server import server_input_power_w, server_internal_power_w


def test_internal_power_sum_identity() -> None:
    p_gpu_w = np.array([200.0, 400.0])
    internal = server_internal_power_w(
        p_gpu_w,
        n_gpus=8,
        p_cpu_w=300.0,
        p_memory_w=100.0,
        p_misc_w=50.0,
    )
    expected = 8 * p_gpu_w + 300.0 + 100.0 + 50.0
    np.testing.assert_allclose(internal, expected)


def test_input_power_divides_by_efficiency() -> None:
    internal = np.array([1880.0, 3480.0])
    ac_input = server_input_power_w(internal, psu_efficiency=0.94)
    np.testing.assert_allclose(ac_input, internal / 0.94)
