"""Facility default helpers: capacity-fraction max ramp."""

from __future__ import annotations

from agents.requirements.facility_defaults import (
    apply_facility_spec_defaults,
    default_max_ramp_mw_per_min,
)
from agents.requirements.schema import DataCenterSpec


def test_default_max_ramp_is_capacity_fraction() -> None:
    assert default_max_ramp_mw_per_min(5.7) == 0.02 * 5.7
    assert default_max_ramp_mw_per_min(100.0) == 2.0


def test_apply_fills_missing_max_ramp() -> None:
    spec = DataCenterSpec(
        site_capacity_mw=5.7,
        number_of_nodes=100,
        gpus_per_node=1,
        gpu_idle_w=80.0,
        gpu_max_w=215.0,
        psu_efficiency=0.92,
        pue=1.2,
        power_factor=0.95,
        workload_type="mixed",
        duration_hours=1.0,
        timestep_seconds=30,
        max_ramp_mw_per_min=None,
    )
    updated = apply_facility_spec_defaults(spec)
    assert updated.max_ramp_mw_per_min == 0.02 * 5.7
    assert spec.max_ramp_mw_per_min is None


def test_apply_preserves_explicit_max_ramp() -> None:
    spec = DataCenterSpec(
        site_capacity_mw=5.7,
        number_of_nodes=100,
        gpus_per_node=1,
        gpu_idle_w=80.0,
        gpu_max_w=215.0,
        psu_efficiency=0.92,
        pue=1.2,
        power_factor=0.95,
        workload_type="mixed",
        duration_hours=1.0,
        timestep_seconds=30,
        max_ramp_mw_per_min=0.5,
    )
    updated = apply_facility_spec_defaults(spec)
    assert updated.max_ramp_mw_per_min == 0.5
    assert updated is spec
