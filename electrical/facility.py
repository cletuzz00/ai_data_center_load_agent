"""Fleet IT load, facility active power, and AC apparent/reactive power."""

from __future__ import annotations

import numpy as np


def it_power_w(p_server_input_w: np.ndarray, n_servers: int) -> np.ndarray:
    """Return IT load: n_servers * P_server_input."""
    return np.asarray(p_server_input_w, dtype=np.float64) * n_servers


def facility_power_w(p_it_w: np.ndarray, pue: float) -> np.ndarray:
    """Return facility active power: P_IT * PUE."""
    return np.asarray(p_it_w, dtype=np.float64) * pue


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
