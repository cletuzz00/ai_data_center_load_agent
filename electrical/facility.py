"""Fleet IT load, facility total power, and overhead breakdown.

PUE convention (no double-counting):
    total_power = it_power * pue
    overhead = total_power - it_power
    cooling = overhead * cooling_fraction_of_overhead
    auxiliary = overhead * (1 - cooling_fraction_of_overhead)
"""

from __future__ import annotations

import numpy as np


def it_power_w(p_server_input_w: np.ndarray, n_servers: int) -> np.ndarray:
    """Return IT load: n_servers * P_server_input."""
    return np.asarray(p_server_input_w, dtype=np.float64) * n_servers


def facility_power_w(p_it_w: np.ndarray, pue: float) -> np.ndarray:
    """Return total facility active power: P_IT * PUE.

    Kept for backward compatibility. Prefer total_power_w.
    """
    return total_power_w(p_it_w, pue)


def total_power_w(p_it_w: np.ndarray, pue: float) -> np.ndarray:
    """Return total facility active power: P_IT * PUE."""
    return np.asarray(p_it_w, dtype=np.float64) * pue


def overhead_breakdown_w(
    p_it_w: np.ndarray,
    pue: float,
    cooling_fraction_of_overhead: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split facility overhead into cooling and auxiliary power.

    Returns (total_w, cooling_w, auxiliary_w) such that:
        total = it * pue
        total = it + cooling + auxiliary
    """
    if not (0.0 <= cooling_fraction_of_overhead <= 1.0):
        raise ValueError(
            "cooling_fraction_of_overhead must be in [0, 1], "
            f"got {cooling_fraction_of_overhead}"
        )
    it_w = np.asarray(p_it_w, dtype=np.float64)
    total_w = total_power_w(it_w, pue)
    overhead_w = total_w - it_w
    cooling_w = overhead_w * cooling_fraction_of_overhead
    auxiliary_w = overhead_w * (1.0 - cooling_fraction_of_overhead)
    return total_w, cooling_w, auxiliary_w


def apparent_power_va(p_facility_w: np.ndarray, power_factor: float) -> np.ndarray:
    """Return apparent power: S = P_facility / power_factor."""
    return np.asarray(p_facility_w, dtype=np.float64) / power_factor


def reactive_power_var(
    p_facility_w: np.ndarray,
    s_facility_va: np.ndarray,
) -> np.ndarray:
    """Return lagging reactive power: Q = sqrt(S^2 - P^2)."""
    active_w = np.asarray(p_facility_w, dtype=np.float64)
    apparent_va = np.asarray(s_facility_va, dtype=np.float64)
    return np.sqrt(np.square(apparent_va) - np.square(active_w))
