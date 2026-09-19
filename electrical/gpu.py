"""GPU electrical power from utilization."""

from __future__ import annotations

import numpy as np


def gpu_power_w(
    utilization: np.ndarray,
    p_idle_w: float,
    p_max_w: float,
) -> np.ndarray:
    """Return GPU power: P_idle + utilization * (P_max - P_idle)."""
    utilization_pu = np.asarray(utilization, dtype=np.float64)
    return p_idle_w + utilization_pu * (p_max_w - p_idle_w)
