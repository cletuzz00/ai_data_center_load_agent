"""Canonical code-generation contract for baseline.py."""

from __future__ import annotations

PROMPT_VERSION = "programmer_v6"

REQUIRED_ENTRYPOINT = "generate_load_profile"

# Primary user-facing electrical output contract.
PRIMARY_COLUMNS = (
    "time_seconds",
    "total_power_mw",
    "it_power_mw",
    "cooling_power_mw",
    "auxiliary_power_mw",
)

# Detailed columns required so ElectricalValidator can check GPU/node/IT equations.
# Finalizer still ships only PRIMARY_COLUMNS in the user-facing load_profile.csv.
REQUIRED_DETAILED_COLUMNS = (
    "gpu_utilization",
    "gpu_power_w",
    "node_power_w",
)

# Optional research columns.
OPTIONAL_DETAILED_COLUMNS = (
    "apparent_power_mva",
    "reactive_power_mvar",
)

# Backward-compatible alias (required + optional detailed).
DETAILED_COLUMNS = REQUIRED_DETAILED_COLUMNS + OPTIONAL_DETAILED_COLUMNS

# Generators must emit primary + required detailed columns.
REQUIRED_COLUMNS = PRIMARY_COLUMNS + REQUIRED_DETAILED_COLUMNS

TRUSTED_APIS = (
    "engine.electrical.agent_profile.build_agent_profile",
    "engine.electrical.gpu.gpu_power_w",
    "engine.electrical.node.node_internal_power_w",
    "engine.electrical.node.node_input_power_w",
    "engine.electrical.facility.it_power_w",
    "engine.electrical.facility.facility_power_w",
    "engine.electrical.facility.total_power_w",
    "engine.electrical.facility.overhead_breakdown_w",
    "engine.electrical.facility.apparent_power_va",
    "engine.electrical.facility.reactive_power_var",
    "engine.electrical.workload.generate_ar1_utilization",
)

API_DESCRIPTION = """
Generate only the workload utilization. Use this trusted electrical entrypoint:

    from engine.electrical.agent_profile import build_agent_profile
    # In generate_load_profile, after constructing utilization:
    return build_agent_profile(spec, utilization)

Pass one finite utilization fraction in [0, 1] for each of
int(round(spec.duration_hours * 3600 / spec.timestep_seconds)) samples.
The builder creates the time axis and all required and recommended columns.
Return its DataFrame unchanged. Do not write your own electrical equations,
unit conversions, capacity caps, ramp limiter, or CSV repair logic.

Do not call engine.electrical.load_generator.generate_load_profile as the public
entrypoint. That function takes DatacenterConfig and different column names.
"""

EQUATIONS_CONTRACT = """
Power chain:

GPU utilization -> GPU power -> node power -> IT power -> total facility power
-> cooling + auxiliary overhead split -> DataFrame -> load_profile.csv

P_gpu(t) = P_gpu_idle + utilization(t) * (P_gpu_max - P_gpu_idle)
P_node_internal(t) = n_gpus * P_gpu(t) + P_cpu + P_memory + P_other
P_node_input(t) = P_node_internal(t) / PSU_efficiency
P_IT(t) = n_nodes * P_node_input(t)
P_total(t) = P_IT(t) * PUE
overhead(t) = P_total(t) - P_IT(t)
P_cooling(t) = overhead(t) * cooling_fraction_of_overhead
P_auxiliary(t) = overhead(t) * (1 - cooling_fraction_of_overhead)

Therefore:
    P_total = P_IT + P_cooling + P_auxiliary
    P_total = P_IT * PUE

Do NOT also add cooling/auxiliary on top of PUE (that would double-count).

The builder computes in W, VA, var and divides by 1,000,000 exactly once at
the output boundary for MW, MVA, Mvar. Never divide watts by 1,000 for MW.
gpu_power_w and node_power_w (AC node input) remain in watts.
The reported gpu_utilization is the utilization that produced these powers.
An explicit max_ramp_mw_per_min bounds utilization changes using the full
facility power swing and the actual timestep. When null, there is no ramp
limit; site_capacity_mw never supplies an implicit limit or scale factor.

Apparent and reactive power:
S(t) = P_total(t) / power_factor
Q(t) = sqrt(S(t)^2 - P_total(t)^2)
"""

OUTPUT_CONTRACT = """
Required function:

    def generate_load_profile(spec: DataCenterSpec) -> pandas.DataFrame

Required PRIMARY columns (user-facing):
    time_seconds, total_power_mw, it_power_mw, cooling_power_mw, auxiliary_power_mw

Required DETAILED columns (equation validation):
    gpu_utilization, gpu_power_w, node_power_w

Recommended DETAILED columns:
    apparent_power_mva, reactive_power_mvar

The builder uses cooling_fraction_of_overhead from the spec when set.
When null, it uses the documented facility default (config/facility_defaults.yaml);
list this fallback in assumptions_used. Do not modify the spec.

Required CLI (CodeExecutor runs exactly):
    python baseline.py --spec spec.json --output outputs/load_profile.csv

Use argparse. Do NOT use sys.argv[1] for the path (that would be the string
"--spec" and fail). Copy this pattern:

    import argparse
    from pathlib import Path
    from agents.requirements.schema import DataCenterSpec

    def main() -> None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--spec", required=True)
        parser.add_argument("--output", default="outputs/load_profile.csv")
        args = parser.parse_args()
        spec = DataCenterSpec.model_validate_json(
            Path(args.spec).read_text(encoding="utf-8")
        )
        frame = generate_load_profile(spec)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)

    if __name__ == "__main__":
        main()

Workload: generate seeded, temporally persistent utilization appropriate to
workload_type using numpy.random.default_rng(random_seed). Held levels,
smoothly varying levels, or another persistent process are fine; AR(1) is
optional. Do not draw independent levels every timestep or invent job schedules
for coarse workloads. If a legacy/programmatic spec supplies workload_model,
honor its job classes, idle floor, and daily cycle in the utilization input.

If cpu_power_w, memory_power_w, other_node_power_w, or random_seed is null,
you may use 0.0 / 0 only if listed in assumptions_used.
Do not invent GPU, PUE, or power-factor values.
Do not modify trusted project modules.
Do not execute code. Do not decide electrical validity.
"""
