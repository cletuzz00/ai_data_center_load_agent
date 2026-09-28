"""Configuration validation tests."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from engine.electrical.schema import DatacenterConfig, load_datacenter_config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_YAML = REPO_ROOT / "config" / "datacenter.yaml"


def test_valid_config_accepts_required_fields(valid_config_dict: dict[str, Any]) -> None:
    config = DatacenterConfig.model_validate(valid_config_dict)
    assert config.server.n_gpus == 8
    assert config.facility.pue == 1.3


def test_missing_required_field_fails(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    del payload["facility"]["pue"]
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_pue_below_one_fails(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    payload["facility"]["pue"] = 0.9
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_power_factor_above_one_fails(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    payload["facility"]["power_factor"] = 1.01
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_psu_efficiency_non_positive_fails(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    payload["server"]["psu_efficiency"] = 0.0
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_idle_power_above_max_fails(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    payload["gpu"]["p_idle_w"] = 800.0
    payload["gpu"]["p_max_w"] = 700.0
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_duration_not_integer_steps_fails(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    payload["time"]["duration_s"] = 10.0
    payload["time"]["timestep_s"] = 3.0
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_constant_mode_requires_utilization(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    payload["workload"] = {"seed": 1, "mode": "constant"}
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_held_mode_requires_hold_steps(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    payload["workload"] = {
        "seed": 1,
        "mode": "held",
        "utilization_min": 0.1,
        "utilization_max": 0.9,
    }
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_site_capacity_non_positive_fails(valid_config_dict: dict[str, Any]) -> None:
    payload = deepcopy(valid_config_dict)
    payload["facility"]["site_capacity_w"] = 0.0
    with pytest.raises(ValidationError):
        DatacenterConfig.model_validate(payload)


def test_example_yaml_loads() -> None:
    config = load_datacenter_config(EXAMPLE_YAML)
    assert config.workload.seed == 42
    assert config.time.duration_s == 3600
    assert config.facility.site_capacity_w == 2_000_000.0
