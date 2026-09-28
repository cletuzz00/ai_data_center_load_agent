"""Orchestrate the electrical chain into a pandas load profile."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from engine.electrical.facility import (
    apparent_power_va,
    it_power_w,
    overhead_breakdown_w,
    reactive_power_var,
)
from engine.electrical.gpu import gpu_power_w
from engine.electrical.schema import DatacenterConfig
from engine.electrical.server import server_input_power_w, server_internal_power_w
from engine.electrical.workload import generate_timestamps, generate_utilization, n_steps

LOAD_PROFILE_COLUMNS = (
    "timestamp",
    "utilization",
    "p_gpu_w",
    "p_server_internal_w",
    "p_server_input_w",
    "p_it_w",
    "p_facility_w",
    "p_cooling_w",
    "p_auxiliary_w",
    "s_facility_va",
    "q_facility_var",
)

PRIMARY_AGENT_COLUMNS = (
    "time_seconds",
    "total_power_mw",
    "it_power_mw",
    "cooling_power_mw",
    "auxiliary_power_mw",
)


def generate_load_profile(config: DatacenterConfig) -> pd.DataFrame:
    """Map utilization through the electrical chain to a time-series DataFrame."""
    step_count = n_steps(config.time)
    utilization = generate_utilization(config.workload, step_count)
    p_gpu = gpu_power_w(utilization, config.gpu.p_idle_w, config.gpu.p_max_w)
    p_server_internal = server_internal_power_w(
        p_gpu,
        config.server.n_gpus,
        config.server.p_cpu_w,
        config.server.p_memory_w,
        config.server.p_misc_w,
    )
    p_server_input = server_input_power_w(
        p_server_internal,
        config.server.psu_efficiency,
    )
    p_it = it_power_w(p_server_input, config.facility.n_servers)
    p_facility, p_cooling, p_auxiliary = overhead_breakdown_w(
        p_it,
        config.facility.pue,
        config.facility.cooling_fraction_of_overhead,
    )
    s_facility = apparent_power_va(p_facility, config.facility.power_factor)
    q_facility = reactive_power_var(p_facility, s_facility)

    return pd.DataFrame(
        {
            "timestamp": generate_timestamps(config.time),
            "utilization": utilization,
            "p_gpu_w": p_gpu,
            "p_server_internal_w": p_server_internal,
            "p_server_input_w": p_server_input,
            "p_it_w": p_it,
            "p_facility_w": p_facility,
            "p_cooling_w": p_cooling,
            "p_auxiliary_w": p_auxiliary,
            "s_facility_va": s_facility,
            "q_facility_var": q_facility,
        }
    )


def write_load_profile_csv(frame: pd.DataFrame, path: Path | str) -> Path:
    """Write a load-profile DataFrame to CSV and return the output path."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return output_path
