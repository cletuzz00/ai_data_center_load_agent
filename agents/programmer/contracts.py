"""Canonical code-generation contract for baseline.py."""

from __future__ import annotations

PROMPT_VERSION = "programmer_v5"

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
Trusted electrical APIs (import these; do not reimplement their equations):

- engine.electrical.gpu.gpu_power_w(utilization, p_idle_w, p_max_w)
- engine.electrical.node.node_internal_power_w(p_gpu_w, n_gpus, p_cpu_w, p_memory_w, p_misc_w)
- engine.electrical.node.node_input_power_w(p_node_internal_w, psu_efficiency)
- engine.electrical.facility.it_power_w(p_node_input_w, n_nodes)
- engine.electrical.facility.total_power_w(p_it_w, pue)
- engine.electrical.facility.overhead_breakdown_w(p_it_w, pue, cooling_fraction_of_overhead)
  -> (total_w, cooling_w, auxiliary_w)
- engine.electrical.facility.facility_power_w(p_it_w, pue)  # alias of total_power_w
- engine.electrical.facility.apparent_power_va(p_facility_w, power_factor)
- engine.electrical.facility.reactive_power_var(p_facility_w, s_facility_va)
- engine.electrical.workload.generate_ar1_utilization(
    n_steps, low=..., high=..., timestep_seconds=..., rng=...,
    correlation_seconds=optional
  ) -> utilization array in [low, high]

Do not call engine.electrical.load_generator.generate_load_profile as the public
entrypoint. That function takes DatacenterConfig and different column names.
Compose the physics functions above, then adapt units and column names.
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

Optional detailed outputs (MW/MVA/MVAR):
S(t) = P_total(t) / power_factor
Q(t) = sqrt(max(S(t)^2 - P_total(t)^2, 0))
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

Use cooling_fraction_of_overhead from the spec when set.
If cooling_fraction_of_overhead is null, use the documented facility default
(config/facility_defaults.yaml, currently 0.85) for the overhead split and list
that in assumptions_used. Electrical validation applies the same default when
the field is unset.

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

Workload: numpy.random.default_rng(random_seed); utilization in [0, 1];
deterministic. If spec.workload_model is set, realize its job classes, idle
floor, and daily cycle as a utilization schedule whose statistics match the
model (mean util, duty cycle).

Otherwise (no workload_model): do NOT draw utilization independently each
timestep. For training / mixed / inference, build a temporally persistent
schedule with engine.electrical.workload.generate_ar1_utilization using
workload bands (training high, inference lower, mixed mid) and
timestep_seconds from the spec. Optional correlation_seconds may come from
config/facility_defaults.yaml (utilization_correlation_seconds). Synthetic
may use a shorter correlation time or held blocks, but still avoid pure
i.i.d. white-noise utilization on fine timesteps.

If cpu_power_w, memory_power_w, other_node_power_w, or random_seed is null,
you may use 0.0 / 0 only if listed in assumptions_used.
Do not invent GPU, PUE, or power-factor values.
Do not modify trusted project modules.
Do not execute code. Do not decide electrical validity.
"""
