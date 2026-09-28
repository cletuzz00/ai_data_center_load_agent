"""Server internal DC power and AC input power."""

from __future__ import annotations

import numpy as np


def server_internal_power_w(
    p_gpu_w: np.ndarray,
    n_gpus: int,
    p_cpu_w: float,
    p_memory_w: float,
    p_misc_w: float,
) -> np.ndarray:
    """Return internal server power from GPUs plus constant auxiliaries."""
    gpu_power = np.asarray(p_gpu_w, dtype=np.float64)
    return n_gpus * gpu_power + p_cpu_w + p_memory_w + p_misc_w


def server_input_power_w(
    p_server_internal_w: np.ndarray,
    psu_efficiency: float,
) -> np.ndarray:
    """Return AC input power: P_internal / PSU_efficiency."""
    return np.asarray(p_server_internal_w, dtype=np.float64) / psu_efficiency
