"""Build an agent-format load profile from a specification and GPU utilization."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from engine.electrical.facility import (
    apparent_power_va,
    it_power_w,
    overhead_breakdown_w,
    reactive_power_var,
)
from engine.electrical.gpu import gpu_power_w
from engine.electrical.node import node_input_power_w, node_internal_power_w

if TYPE_CHECKING:
    from agents.requirements.schema import DataCenterSpec

_BASE_UNITS_PER_MEGA = 1_000_000.0  # W/MW, VA/MVA, var/Mvar
_Number = TypeVar("_Number", int, float)


def _required(value: _Number | None, field: str) -> _Number:
    if value is None or not isfinite(value):
        raise ValueError(f"{field} must have a finite value")
    return value


def _limit_utilization(
    target: np.ndarray, limit_mw_per_min: float, dt_seconds: int, swing_w: float
) -> np.ndarray:
    """Track targets from the previous *realized* utilization, not the previous target."""
    if not isfinite(limit_mw_per_min) or limit_mw_per_min <= 0.0:
        raise ValueError("max_ramp_mw_per_min must be finite and positive when set")
    if target.size < 2 or swing_w == 0.0:
        return target
    step_w = limit_mw_per_min * _BASE_UNITS_PER_MEGA * dt_seconds / 60.0
    max_step = step_w / swing_w
    if max_step >= 1.0:
        return target
    realized = target.copy()
    for i in range(1, len(realized)):
        previous = realized[i - 1]
        realized[i] = min(max(target[i], previous - max_step), previous + max_step)
    return realized


def build_agent_profile(spec: DataCenterSpec, utilization: ArrayLike) -> pd.DataFrame:
    """Apply the deterministic electrical chain to a per-sample utilization vector.

    All active powers are in watts until the output boundary. Site capacity
    does not change this calculation. Only a supplied facility ramp limit
    constrains the requested utilization, before any powers are computed.
    """
    duration_h = _required(spec.duration_hours, "duration_hours")
    dt = _required(spec.timestep_seconds, "timestep_seconds")
    if duration_h <= 0 or dt <= 0:
        raise ValueError("duration_hours and timestep_seconds must be positive")
    count = int(round(duration_h * 3600.0 / dt))
    util = np.asarray(utilization, dtype=np.float64)
    if count < 1:
        raise ValueError("spec duration and timestep must span at least one sample")
    if util.shape != (count,):
        raise ValueError(f"expected utilization shape ({count},), got {util.shape}")
    if not np.all(np.isfinite(util) & (util >= 0.0) & (util <= 1.0)):
        raise ValueError("utilization must contain finite values in [0, 1]")

    idle_w = _required(spec.gpu_idle_w, "gpu_idle_w")
    max_w = _required(spec.gpu_max_w, "gpu_max_w")
    gpus = _required(spec.gpus_per_node, "gpus_per_node")
    nodes = _required(spec.number_of_nodes, "number_of_nodes")
    efficiency = _required(spec.psu_efficiency, "psu_efficiency")
    pue = _required(spec.pue, "pue")
    pf = _required(spec.power_factor, "power_factor")
    if not (0 <= idle_w <= max_w and gpus >= 1 and nodes >= 1):
        raise ValueError("require 0 <= GPU idle <= max watts and positive fleet counts")
    if not (0 < efficiency <= 1 and 0 < pf <= 1 and pue >= 1):
        raise ValueError("require PSU efficiency and power factor in (0, 1], PUE >= 1")
    if spec.max_ramp_mw_per_min is not None:
        # dP_facility/du: constant node accessories contribute no dynamic power.
        swing_w = (max_w - idle_w) * gpus * nodes * pue / efficiency
        util = _limit_utilization(util, spec.max_ramp_mw_per_min, dt, swing_w)

    gpu_w = gpu_power_w(util, idle_w, max_w)
    internal_w = node_internal_power_w(
        gpu_w,
        gpus,
        spec.cpu_power_w or 0.0,
        spec.memory_power_w or 0.0,
        spec.other_node_power_w or 0.0,
    )
    node_w = node_input_power_w(internal_w, efficiency)
    it_w = it_power_w(node_w, nodes)
    cooling_fraction = spec.cooling_fraction_of_overhead
    if cooling_fraction is None:
        from agents.requirements.facility_defaults import default_cooling_fraction_of_overhead

        cooling_fraction = default_cooling_fraction_of_overhead()
    total_w, cooling_w, aux_w = overhead_breakdown_w(it_w, pue, cooling_fraction)
    s_va = apparent_power_va(total_w, pf)
    q_var = reactive_power_var(total_w, s_va)

    return pd.DataFrame({
        "time_seconds": np.arange(count, dtype=np.float64) * dt,
        "total_power_mw": total_w / _BASE_UNITS_PER_MEGA,
        "it_power_mw": it_w / _BASE_UNITS_PER_MEGA,
        "cooling_power_mw": cooling_w / _BASE_UNITS_PER_MEGA,
        "auxiliary_power_mw": aux_w / _BASE_UNITS_PER_MEGA,
        "gpu_utilization": util,
        "gpu_power_w": gpu_w,
        "node_power_w": node_w,
        "apparent_power_mva": s_va / _BASE_UNITS_PER_MEGA,
        "reactive_power_mvar": q_var / _BASE_UNITS_PER_MEGA,
    })
