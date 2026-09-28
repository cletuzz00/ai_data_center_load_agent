"""Phase A: PUE / cooling / auxiliary reconciliation and primary schema."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.electrical.facility import overhead_breakdown_w, total_power_w
from agents.programmer.contracts import PRIMARY_COLUMNS, REQUIRED_COLUMNS
from agents.requirements.facility_defaults import default_cooling_fraction_of_overhead
from agents.requirements.schema import DataCenterSpec
from tests.electrical_validator.helpers import build_consistent_profile, make_execution_result
from engine.validation.validator import ElectricalValidator


def test_overhead_breakdown_reconciles_with_pue() -> None:
    it_w = np.array([75.0e6])  # 75 MW in watts
    pue = 1.2
    cooling_fraction = 0.85
    total_w, cooling_w, aux_w = overhead_breakdown_w(it_w, pue, cooling_fraction)
    assert total_w[0] == pytest.approx(90.0e6)
    assert cooling_w[0] == pytest.approx(12.75e6)
    assert aux_w[0] == pytest.approx(2.25e6)
    assert total_w[0] == pytest.approx(it_w[0] + cooling_w[0] + aux_w[0])
    assert total_power_w(it_w, pue)[0] == pytest.approx(total_w[0])


def test_primary_columns_contract() -> None:
    assert REQUIRED_COLUMNS == PRIMARY_COLUMNS
    assert PRIMARY_COLUMNS == (
        "time_seconds",
        "total_power_mw",
        "it_power_mw",
        "cooling_power_mw",
        "auxiliary_power_mw",
    )


def test_cooling_fraction_default_from_yaml() -> None:
    assert default_cooling_fraction_of_overhead() == pytest.approx(0.85)


def test_validator_assumes_default_when_cooling_fraction_unset(tmp_path: Path) -> None:
    from engine.validation.checks._helpers import resolve_cooling_fraction

    spec = DataCenterSpec(
        site_capacity_mw=100.0,
        number_of_servers=100,
        gpus_per_server=8,
        gpu_idle_w=100.0,
        gpu_max_w=700.0,
        cpu_power_w=300.0,
        memory_power_w=150.0,
        other_server_power_w=100.0,
        psu_efficiency=0.95,
        pue=1.2,
        power_factor=0.95,
        cooling_fraction_of_overhead=None,
        workload_type="training",
        duration_hours=120.0 / 3600.0,
        timestep_seconds=60,
        random_seed=0,
    )
    assert resolve_cooling_fraction(spec) == pytest.approx(0.85)
    it = 75.0
    total = it * 1.2
    overhead = total - it
    frame = pd.DataFrame(
        {
            "time_seconds": [0.0, 60.0],
            "total_power_mw": [total, total],
            "it_power_mw": [it, it],
            "cooling_power_mw": [overhead * 0.85, overhead * 0.85],
            "auxiliary_power_mw": [overhead * 0.15, overhead * 0.15],
        }
    )
    execution = make_execution_result(tmp_path, spec, frame)
    result = ElectricalValidator(runs_dir=tmp_path).validate(spec, execution)
    assert result.passed is True
    assert not any(v.code == "INVALID_OVERHEAD_CONFIGURATION" for v in result.blocking_violations)


def test_validator_accepts_reconciled_profile(tmp_path: Path) -> None:
    spec = DataCenterSpec(
        site_capacity_mw=100.0,
        number_of_servers=100,
        gpus_per_server=8,
        gpu_idle_w=100.0,
        gpu_max_w=700.0,
        cpu_power_w=300.0,
        memory_power_w=150.0,
        other_server_power_w=100.0,
        psu_efficiency=0.95,
        pue=1.2,
        power_factor=0.95,
        cooling_fraction_of_overhead=0.85,
        workload_type="training",
        duration_hours=120.0 / 3600.0,
        timestep_seconds=60,
        random_seed=0,
    )
    it = 75.0
    total = it * 1.2
    overhead = total - it
    synthetic = pd.DataFrame(
        {
            "time_seconds": [0.0, 60.0],
            "total_power_mw": [total, total],
            "it_power_mw": [it, it],
            "cooling_power_mw": [overhead * 0.85, overhead * 0.85],
            "auxiliary_power_mw": [overhead * 0.15, overhead * 0.15],
        }
    )
    execution = make_execution_result(tmp_path, spec, synthetic)
    result = ElectricalValidator(runs_dir=tmp_path).validate(spec, execution)
    assert result.passed is True
    assert result.metrics.peak_total_power_mw == pytest.approx(90.0)
    assert result.metrics.peak_cooling_power_mw == pytest.approx(12.75)
    assert result.metrics.peak_auxiliary_power_mw == pytest.approx(2.25)


def test_validator_capacity_on_total_power(tmp_path: Path) -> None:
    spec = DataCenterSpec(
        site_capacity_mw=100.0,
        number_of_servers=100,
        gpus_per_server=8,
        gpu_idle_w=100.0,
        gpu_max_w=700.0,
        cpu_power_w=0.0,
        memory_power_w=0.0,
        other_server_power_w=0.0,
        psu_efficiency=0.95,
        pue=1.2,
        power_factor=0.95,
        cooling_fraction_of_overhead=0.85,
        workload_type="training",
        duration_hours=120.0 / 3600.0,
        timestep_seconds=60,
        random_seed=0,
    )
    it = 90.0
    total = it * 1.2  # 108 MW > 100 MW capacity
    overhead = total - it
    frame = pd.DataFrame(
        {
            "time_seconds": [0.0, 60.0],
            "total_power_mw": [total, total],
            "it_power_mw": [it, it],
            "cooling_power_mw": [overhead * 0.85, overhead * 0.85],
            "auxiliary_power_mw": [overhead * 0.15, overhead * 0.15],
        }
    )
    execution = make_execution_result(tmp_path, spec, frame)
    result = ElectricalValidator(runs_dir=tmp_path).validate(spec, execution)
    assert result.passed is False
    codes = {v.code for v in result.blocking_violations}
    assert "TOTAL_POWER_EXCEEDS_CAPACITY" in codes or "SITE_CAPACITY_EXCEEDED" in codes
