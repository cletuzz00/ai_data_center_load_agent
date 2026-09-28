"""FeasibilityChecker unit tests."""

from __future__ import annotations

import pytest

from engine.feasibility.checker import FeasibilityChecker
from engine.objectives.models import ObjectiveSpec
from agents.requirements.schema import DataCenterSpec


def test_feasible_system() -> None:
    spec = DataCenterSpec(
        site_capacity_mw=200.0,
        number_of_servers=100,
        gpus_per_server=8,
        gpu_idle_w=100.0,
        gpu_max_w=700.0,
        cpu_power_w=0.0,
        memory_power_w=0.0,
        other_server_power_w=0.0,
        psu_efficiency=1.0,
        pue=1.2,
        cooling_fraction_of_overhead=0.85,
    )
    result = FeasibilityChecker().check(spec)
    assert result.feasible is True
    assert result.status == "feasible"


def test_minimum_power_exceeds_capacity() -> None:
    # idle IT = 100 servers * 8 * 100 W / 1e6 = 0.08 MW... need larger idle.
    # Use huge idle so min total > capacity.
    spec = DataCenterSpec(
        site_capacity_mw=100.0,
        number_of_servers=10_000,
        gpus_per_server=8,
        gpu_idle_w=1500.0,
        gpu_max_w=2000.0,
        cpu_power_w=0.0,
        memory_power_w=0.0,
        other_server_power_w=0.0,
        psu_efficiency=1.0,
        pue=1.2,
        cooling_fraction_of_overhead=0.85,
    )
    # min IT = 10000 * 8 * 1500 / 1e6 = 120 MW; min total = 144 MW > 100
    result = FeasibilityChecker().check(spec)
    assert result.feasible is False
    assert any(i.code == "MINIMUM_POWER_EXCEEDS_SITE_CAPACITY" for i in result.issues)


def test_target_exceeds_capacity() -> None:
    spec = DataCenterSpec(
        site_capacity_mw=100.0,
        number_of_servers=10,
        gpus_per_server=8,
        gpu_idle_w=100.0,
        gpu_max_w=700.0,
        psu_efficiency=1.0,
        pue=1.2,
    )
    objective = ObjectiveSpec(target_total_power_mw=120.0)
    result = FeasibilityChecker().check(spec, objective)
    assert result.feasible is False
    assert any(i.code == "TARGET_EXCEEDS_SITE_CAPACITY" for i in result.issues)


def test_target_below_minimum() -> None:
    spec = DataCenterSpec(
        site_capacity_mw=500.0,
        number_of_servers=10_000,
        gpus_per_server=8,
        gpu_idle_w=1500.0,
        gpu_max_w=2000.0,
        psu_efficiency=1.0,
        pue=1.2,
    )
    # min total ~144 MW
    objective = ObjectiveSpec(target_total_power_mw=10.0)
    result = FeasibilityChecker().check(spec, objective)
    assert result.feasible is False
    assert any(i.code == "TARGET_BELOW_MINIMUM_POWER" for i in result.issues)
