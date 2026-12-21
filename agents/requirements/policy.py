"""Central readiness and clarification policy."""

from __future__ import annotations

REQUIRED_FOR_BASELINE = frozenset(
    {
        "site_capacity_mw",
        "number_of_nodes",
        "gpus_per_node",
        "gpu_idle_w",
        "gpu_max_w",
        "psu_efficiency",
        "pue",
        "power_factor",
        "workload_type",
        "duration_hours",
        "timestep_seconds",
    }
)

QUESTION_PRIORITY = (
    "site_capacity_mw",
    "workload_type",
    "number_of_nodes",
    "gpus_per_node",
    "gpu_idle_w",
    "gpu_max_w",
    "psu_efficiency",
    "pue",
    "power_factor",
    "duration_hours",
    "timestep_seconds",
    "max_ramp_mw_per_min",
)

QUESTION_GROUPS = (
    frozenset({"number_of_nodes", "gpus_per_node"}),
    frozenset({"gpu_idle_w", "gpu_max_w"}),
    frozenset({"duration_hours", "timestep_seconds"}),
)

MAX_CLARIFICATION_QUESTIONS = 5

FIELD_LABELS = {
    "site_capacity_mw": "site capacity (MW)",
    "number_of_nodes": "number of nodes",
    "gpus_per_node": "GPUs per node",
    "gpu_model": "GPU model",
    "gpu_idle_w": "GPU idle power (W)",
    "gpu_max_w": "GPU max power (W)",
    "cpu_power_w": "CPU power (W)",
    "memory_power_w": "memory power (W)",
    "other_node_power_w": "miscellaneous node power (W)",
    "psu_efficiency": "PSU efficiency",
    "pue": "PUE",
    "power_factor": "power factor",
    "cooling_fraction_of_overhead": "cooling fraction of facility overhead",
    "workload_type": "workload type",
    "workload_model": "structured workload / job-scheduling model",
    "duration_hours": "simulation duration (hours)",
    "timestep_seconds": "timestep (seconds)",
    "max_ramp_mw_per_min": "max ramp (MW/min)",
    "random_seed": "random seed",
    "project_name": "project name",
}
