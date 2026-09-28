"""Deterministic validator tests, including intentionally invalid profiles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.electrical.load_generator import generate_load_profile
from engine.electrical.schema import DatacenterConfig, load_datacenter_config
from engine.validation.m1_validator import validate_load_profile


@pytest.fixture
def valid_profile(datacenter_config: DatacenterConfig) -> pd.DataFrame:
    return generate_load_profile(datacenter_config)


def _mutate(frame: pd.DataFrame, column: str, index: int, value: float) -> pd.DataFrame:
    mutated = frame.copy()
    mutated.loc[index, column] = value
    return mutated


def test_valid_generated_profile_passes(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    result = validate_load_profile(valid_profile, datacenter_config)
    assert result.passed
    assert result.failures == []
    assert result.peak_it_mw == pytest.approx(valid_profile["p_it_w"].max() / 1e6)
    assert result.average_it_mw == pytest.approx(valid_profile["p_it_w"].mean() / 1e6)
    assert result.peak_facility_mw == pytest.approx(
        valid_profile["p_facility_w"].max() / 1e6
    )
    assert result.average_facility_mw == pytest.approx(
        valid_profile["p_facility_w"].mean() / 1e6
    )
    assert result.peak_reactive_mvar == pytest.approx(
        valid_profile["q_facility_var"].max() / 1e6
    )


def test_example_yaml_profile_passes() -> None:
    config = load_datacenter_config(
        Path(__file__).resolve().parents[1] / "config" / "datacenter.yaml"
    )
    result = validate_load_profile(generate_load_profile(config), config)
    assert result.passed


def test_nan_values_fail(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    result = validate_load_profile(
        _mutate(valid_profile, "p_it_w", 0, np.nan),
        datacenter_config,
    )
    assert not result.passed
    assert any("NaN values" in failure for failure in result.failures)


def test_infinite_values_fail(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    result = validate_load_profile(
        _mutate(valid_profile, "p_facility_w", 1, np.inf),
        datacenter_config,
    )
    assert not result.passed
    assert any("infinite values" in failure for failure in result.failures)


def test_negative_electrical_load_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    result = validate_load_profile(
        _mutate(valid_profile, "p_server_input_w", 0, -10.0),
        datacenter_config,
    )
    assert not result.passed
    assert any("negative electrical load" in failure for failure in result.failures)


def test_utilization_outside_unit_interval_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    above = validate_load_profile(
        _mutate(valid_profile, "utilization", 0, 1.2),
        datacenter_config,
    )
    below = validate_load_profile(
        _mutate(valid_profile, "utilization", 0, -0.1),
        datacenter_config,
    )
    assert not above.passed
    assert not below.passed
    assert any("GPU utilization is outside [0, 1]" in failure for failure in above.failures)
    assert any("GPU utilization is outside [0, 1]" in failure for failure in below.failures)


def test_gpu_power_outside_bounds_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    result = validate_load_profile(
        _mutate(valid_profile, "p_gpu_w", 0, datacenter_config.gpu.p_max_w + 50.0),
        datacenter_config,
    )
    assert not result.passed
    assert any("GPU power is outside configured" in failure for failure in result.failures)


def test_non_positive_it_power_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    result = validate_load_profile(
        _mutate(valid_profile, "p_it_w", 2, 0.0),
        datacenter_config,
    )
    assert not result.passed
    assert any("IT power is not greater than 0" in failure for failure in result.failures)


def test_facility_below_it_power_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    mutated = valid_profile.copy()
    mutated.loc[0, "p_facility_w"] = mutated.loc[0, "p_it_w"] * 0.5
    result = validate_load_profile(mutated, datacenter_config)
    assert not result.passed
    assert any("facility power is less than IT power" in failure for failure in result.failures)


def test_facility_above_site_capacity_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    result = validate_load_profile(
        _mutate(
            valid_profile,
            "p_facility_w",
            0,
            datacenter_config.facility.site_capacity_w + 1.0,
        ),
        datacenter_config,
    )
    assert not result.passed
    assert any(
        "facility power exceeds configured site capacity" in failure
        for failure in result.failures
    )


def test_power_factor_outside_unit_interval_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    mutated = valid_profile.copy()
    mutated.loc[0, "s_facility_va"] = mutated.loc[0, "p_facility_w"] * 0.5
    result = validate_load_profile(mutated, datacenter_config)
    assert not result.passed
    assert any("power factor is outside [0, 1]" in failure for failure in result.failures)


def test_negative_reactive_power_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    result = validate_load_profile(
        _mutate(valid_profile, "q_facility_var", 0, -25.0),
        datacenter_config,
    )
    assert not result.passed
    assert any("reactive power is negative" in failure for failure in result.failures)


def test_non_monotonic_timestamps_fail(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    mutated = valid_profile.copy()
    mutated.loc[3, "timestamp"] = mutated.loc[1, "timestamp"]
    result = validate_load_profile(mutated, datacenter_config)
    assert not result.passed
    assert any(
        "timestamps are not strictly increasing" in failure for failure in result.failures
    )


def test_irregular_timestep_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    mutated = valid_profile.copy()
    mutated.loc[4, "timestamp"] = mutated.loc[3, "timestamp"] + pd.Timedelta(seconds=5)
    result = validate_load_profile(mutated, datacenter_config)
    assert not result.passed
    assert any("timestep is not constant" in failure for failure in result.failures)


def test_pue_inconsistency_fails(
    datacenter_config: DatacenterConfig,
    valid_profile: pd.DataFrame,
) -> None:
    mutated = valid_profile.copy()
    mutated.loc[0, "p_facility_w"] = mutated.loc[0, "p_it_w"] * (
        datacenter_config.facility.pue + 0.4
    )
    result = validate_load_profile(mutated, datacenter_config)
    assert not result.passed
    assert any(
        "PUE calculation is not internally consistent" in failure
        for failure in result.failures
    )


def test_missing_columns_fail(datacenter_config: DatacenterConfig) -> None:
    result = validate_load_profile(pd.DataFrame({"utilization": [0.5]}), datacenter_config)
    assert not result.passed
    assert any("missing required columns" in failure for failure in result.failures)
    assert np.isnan(result.peak_it_mw)
