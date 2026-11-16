"""Central blocking codes and score category weights."""

from __future__ import annotations

from agents.programmer.contracts import DETAILED_COLUMNS, PRIMARY_COLUMNS

BLOCKING_CODES = frozenset(
    {
        "MISSING_REQUIRED_COLUMN",
        "NAN_DETECTED",
        "INFINITE_VALUE",
        "NEGATIVE_ACTIVE_POWER",
        "NEGATIVE_IT_POWER",
        "NEGATIVE_COOLING_POWER",
        "NEGATIVE_AUXILIARY_POWER",
        "GPU_UTILIZATION_OUT_OF_BOUNDS",
        "GPU_POWER_BELOW_IDLE",
        "GPU_POWER_ABOVE_MAX",
        "GPU_POWER_MODEL_MISMATCH",
        "NODE_POWER_MISMATCH",
        "IT_POWER_MISMATCH",
        "FACILITY_POWER_MISMATCH",
        "FACILITY_POWER_BELOW_IT_POWER",
        "TOTAL_POWER_MISMATCH",
        "PUE_TOTAL_POWER_MISMATCH",
        "COOLING_POWER_MISMATCH",
        "AUXILIARY_POWER_MISMATCH",
        "OVERHEAD_SPLIT_MISMATCH",
        "INVALID_PUE",
        "PUE_MISMATCH",
        "SITE_CAPACITY_EXCEEDED",
        "TOTAL_POWER_EXCEEDS_CAPACITY",
        "IT_POWER_BELOW_FLEET_IDLE",
        "IT_POWER_ABOVE_FLEET_MAX",
        "INVALID_POWER_FACTOR",
        "APPARENT_POWER_MISMATCH",
        "REACTIVE_POWER_MISMATCH",
        "RAMP_RATE_EXCEEDED",
        "NON_MONOTONIC_TIME",
        "INVALID_TIMESTEP",
        "VALIDATION_CHECK_ERROR",
        "INVALID_OVERHEAD_CONFIGURATION",
        "PROFILE_CONSTANT",
        "UTILIZATION_TOO_FLAT",
        "LOAD_FACTOR_OUT_OF_RANGE",
        "RAMP_FRACTION_OUT_OF_RANGE",
        "CAPACITY_PINNED",
        "PROFILE_WHITE_NOISE",
        "WORKLOAD_MEAN_UTIL_MISMATCH",
    }
)

# Score category -> (check_name(s), points). All-or-nothing per category.
# Skipped equation checks do NOT earn points (see scoring.compute_score).
SCORE_CATEGORIES: dict[str, tuple[tuple[str, ...], float]] = {
    "data_quality": (("data_quality",), 12.0),
    "time_axis": (("time_axis",), 8.0),
    "gpu": (("gpu",), 10.0),
    "node": (("node",), 8.0),
    "it_power": (("it_power",), 8.0),
    "fleet_envelope": (("fleet_envelope",), 10.0),
    "facility": (("facility",), 12.0),
    "capacity": (("capacity",), 12.0),
    "plausibility": (("plausibility",), 10.0),
    "apparent_reactive": (("power_factor", "reactive_power"), 5.0),
    "ramp_rate": (("ramp_rate",), 5.0),
}

VALIDATOR_VERSION = "electrical_validator_v3"

REQUIRED_PROFILE_COLUMNS = PRIMARY_COLUMNS + (
    "gpu_utilization",
    "gpu_power_w",
    "node_power_w",
)

# Alias retained for helpers importing the old name.
REQUIRED_DETAILED_COLUMNS = DETAILED_COLUMNS
