"""Independent fixtures for the public agent output boundary."""

from __future__ import annotations

import numpy as np
import pytest

from agents.programmer.contracts import DETAILED_COLUMNS, PRIMARY_COLUMNS
from agents.requirements.schema import DataCenterSpec
from engine.electrical.agent_profile import build_agent_profile


def spec_for(samples: int, dt: int, **overrides: object) -> DataCenterSpec:
    return DataCenterSpec.model_validate({
        "duration_hours": samples * dt / 3600, "timestep_seconds": dt,
        "gpu_idle_w": 20, "gpu_max_w": 80, "gpus_per_node": 2,
        "cpu_power_w": 4, "memory_power_w": 6, "other_node_power_w": 10,
        "number_of_nodes": 1, "psu_efficiency": 0.75, "pue": 1.25,
        "cooling_fraction_of_overhead": 0.75, "power_factor": 0.8,
        **overrides,
    })


@pytest.mark.parametrize(
    ("nodes", "expected"), [
        (1,          [0.00020, 0.00016, 0.00003, 0.00001, 0.00025, 0.00015]),
        (10,         [0.002,   0.0016,  0.0003,  0.0001,  0.0025,  0.0015]),
        (10_000,     [2.0,     1.6,     0.3,     0.1,     2.5,     1.5]),
        (10_000_000, [2000,    1600,    300,     100,     2500,    1500]),
    ], ids=["200W", "2kW", "2MW", "2GW"],
)
def test_hand_calculated_output_units(nodes: int, expected: list[float]) -> None:
    # 50 W/GPU; (2*50 + 4+6+10)/0.75 = 160 W AC/node.
    # Each node accounts for 200 W total, 30 W cooling, 10 W auxiliary,
    # 250 VA apparent and 150 var reactive (3-4-5 power triangle).
    frame = build_agent_profile(spec_for(1, 17, number_of_nodes=nodes), [0.5])
    assert tuple(frame) == PRIMARY_COLUMNS + DETAILED_COLUMNS
    row = frame.iloc[0]
    np.testing.assert_array_equal(
        row[["time_seconds", "gpu_utilization", "gpu_power_w", "node_power_w"]],
        [0, 0.5, 50, 160],
    )
    np.testing.assert_allclose(
        row[[*PRIMARY_COLUMNS[1:], "apparent_power_mva", "reactive_power_mvar"]],
        expected, rtol=1e-14, atol=0,
    )


def ramp_spec(count: int, dt: int, **overrides: object) -> DataCenterSpec:
    return spec_for(
        count, dt, gpu_idle_w=100, gpu_max_w=500, gpus_per_node=4,
        cpu_power_w=80, memory_power_w=0, other_node_power_w=0,
        number_of_nodes=1000, psu_efficiency=0.8, pue=1.5,
        site_capacity_mw=0.01, **overrides,
    )


@pytest.mark.parametrize(("dt", "realized"), [
    (30,  [0.25, 0.35, 0.45, 0.35, 0.30]),
    (120, [0.25, 0.65, 1.00, 0.60, 0.30]),
])
def test_explicit_ramp_applies_to_utilization_before_all_powers(
    dt: int, realized: list[float],
) -> None:
    # Fleet total = 0.9 MW idle + 3.0 MW/u. A 0.6 MW/min limit allows
    # a utilization step of 0.10 per 30s or 0.40 per 120s.
    target = np.array([0.25, 1, 1, 0, 0.3])
    before = target.copy()
    frame = build_agent_profile(ramp_spec(5, dt, max_ramp_mw_per_min=0.6), target)
    u = np.array(realized)
    total = 0.9 + 3.0 * u
    np.testing.assert_array_equal(target, before)
    np.testing.assert_array_equal(frame.time_seconds, [0, dt, 2 * dt, 3 * dt, 4 * dt])
    np.testing.assert_allclose(frame.gpu_utilization, u)
    np.testing.assert_allclose(frame.gpu_power_w, 100 + 400 * u)
    np.testing.assert_allclose(frame.node_power_w, 600 + 2000 * u)
    np.testing.assert_allclose(frame.it_power_mw, 0.6 + 2.0 * u)
    np.testing.assert_allclose(frame.total_power_mw, total)
    np.testing.assert_allclose(frame.cooling_power_mw, (0.3 + u) * 0.75)
    np.testing.assert_allclose(frame.auxiliary_power_mw, (0.3 + u) * 0.25)
    np.testing.assert_allclose(frame.apparent_power_mva, total * 1.25)
    np.testing.assert_allclose(frame.reactive_power_mvar, total * 0.75)
    assert np.abs(np.diff(frame.total_power_mw)).max() * 60 / dt == pytest.approx(0.6)


def test_omitted_limit_never_caps_or_scales_the_profile_to_capacity() -> None:
    spec = ramp_spec(3, 30)
    assert spec.max_ramp_mw_per_min is None
    frame = build_agent_profile(spec, [0, 1, 0.5])
    np.testing.assert_array_equal(frame.gpu_utilization, [0, 1, 0.5])
    np.testing.assert_allclose(frame.total_power_mw, [0.9, 3.9, 2.4])
    np.testing.assert_allclose(frame.it_power_mw, [0.6, 2.6, 1.6])


def test_single_sample_with_limit_and_zero_sensitivity() -> None:
    single = build_agent_profile(ramp_spec(1, 30, max_ramp_mw_per_min=0.01), [0.7])
    assert single.time_seconds.tolist() == [0]
    assert single.gpu_utilization.tolist() == [0.7]
    zero_swing = spec_for(3, 10, gpu_idle_w=50, gpu_max_w=50, max_ramp_mw_per_min=1e-10)
    frame = build_agent_profile(zero_swing, [0.0, 1.0, 0.125])
    np.testing.assert_array_equal(frame.gpu_utilization, [0.0, 1.0, 0.125])
    np.testing.assert_allclose(frame.total_power_mw, [0.0002] * 3)


@pytest.mark.parametrize("bad", [[0.1], [[0.1], [0.2]], [0, np.nan], [0, np.inf], [-0.1, 1], [0, 1.1]])
def test_rejects_bad_utilization_without_clipping_or_resampling(bad: list) -> None:
    with pytest.raises(ValueError, match="utilization"):
        build_agent_profile(spec_for(2, 60), bad)
