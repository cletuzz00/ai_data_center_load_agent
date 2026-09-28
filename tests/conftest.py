"""Shared fixtures for Milestone 1 electrical tests."""

from __future__ import annotations

from typing import Any

import pytest

from engine.electrical.schema import DatacenterConfig


@pytest.fixture
def valid_config_dict() -> dict[str, Any]:
    return {
        "time": {
            "duration_s": 10.0,
            "timestep_s": 1.0,
            "start": "2026-01-01T00:00:00Z",
        },
        "workload": {
            "seed": 42,
            "mode": "uniform",
            "utilization_min": 0.2,
            "utilization_max": 0.95,
        },
        "gpu": {
            "p_idle_w": 100.0,
            "p_max_w": 700.0,
        },
        "server": {
            "n_gpus": 8,
            "p_cpu_w": 300.0,
            "p_memory_w": 100.0,
            "p_misc_w": 50.0,
            "psu_efficiency": 0.94,
        },
        "facility": {
            "n_servers": 4,
            "pue": 1.3,
            "power_factor": 0.95,
            "site_capacity_w": 100000.0,
        },
    }


@pytest.fixture
def datacenter_config(valid_config_dict: dict[str, Any]) -> DatacenterConfig:
    return DatacenterConfig.model_validate(valid_config_dict)
