"""Facility and AC power equation tests."""

from __future__ import annotations

import numpy as np

from engine.electrical.facility import (
    apparent_power_va,
    facility_power_w,
    it_power_w,
    reactive_power_var,
)


def test_it_and_facility_scale() -> None:
    p_server_input_w = np.array([2000.0, 4000.0])
    p_it = it_power_w(p_server_input_w, n_servers=10)
    p_facility = facility_power_w(p_it, pue=1.3)
    np.testing.assert_allclose(p_it, [20_000.0, 40_000.0])
    np.testing.assert_allclose(p_facility, p_it * 1.3)


def test_apparent_power_divides_by_power_factor() -> None:
    p_facility_w = np.array([13_000.0, 26_000.0])
    s_va = apparent_power_va(p_facility_w, power_factor=0.95)
    np.testing.assert_allclose(s_va, p_facility_w / 0.95)


def test_power_triangle_identity() -> None:
    p_facility_w = np.array([13_000.0, 26_000.0, 0.0])
    s_va = apparent_power_va(p_facility_w, power_factor=0.95)
    q_var = reactive_power_var(p_facility_w, s_va)
    np.testing.assert_allclose(np.square(p_facility_w) + np.square(q_var), np.square(s_va))
    assert np.all(q_var >= 0.0)


def test_unity_power_factor_has_zero_reactive() -> None:
    p_facility_w = np.array([5_000.0])
    s_va = apparent_power_va(p_facility_w, power_factor=1.0)
    q_var = reactive_power_var(p_facility_w, s_va)
    np.testing.assert_allclose(q_var, [0.0], atol=1e-12)
