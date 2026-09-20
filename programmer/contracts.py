"""Canonical code-generation contract for baseline.py."""

from __future__ import annotations

PROMPT_VERSION = "programmer_v2"

REQUIRED_ENTRYPOINT = "generate_load_profile"

REQUIRED_COLUMNS = (
    "time_seconds",
    "gpu_utilization",
    "gpu_power_w",
    "server_power_w",
    "it_power_mw",
    "facility_power_mw",
    "apparent_power_mva",
    "reactive_power_mvar",
)

TRUSTED_APIS = (
    "electrical.gpu.gpu_power_w",
    "electrical.server.server_internal_power_w",
    "electrical.server.server_input_power_w",
    "electrical.facility.it_power_w",
    "electrical.facility.facility_power_w",
    "electrical.facility.apparent_power_va",
    "electrical.facility.reactive_power_var",
)

API_DESCRIPTION = """
Trusted electrical APIs (import these; do not reimplement their equations):

- electrical.gpu.gpu_power_w(utilization, p_idle_w, p_max_w)
- electrical.server.server_internal_power_w(p_gpu_w, n_gpus, p_cpu_w, p_memory_w, p_misc_w)
- electrical.server.server_input_power_w(p_server_internal_w, psu_efficiency)
- electrical.facility.it_power_w(p_server_input_w, n_servers)
- electrical.facility.facility_power_w(p_it_w, pue)
- electrical.facility.apparent_power_va(p_facility_w, power_factor)
- electrical.facility.reactive_power_var(p_facility_w, s_facility_va)

Do not call electrical.load_generator.generate_load_profile as the public
entrypoint. That function takes DatacenterConfig and different column names.
Compose the physics functions above, then adapt units and column names.
"""

EQUATIONS_CONTRACT = """
Power chain:

GPU utilization -> GPU power -> server power -> IT power -> facility power
-> active and reactive electrical load -> DataFrame -> load_profile.csv

P_gpu(t) = P_gpu_idle + utilization(t) * (P_gpu_max - P_gpu_idle)
P_server_internal(t) = n_gpus * P_gpu(t) + P_cpu + P_memory + P_other
P_server_input(t) = P_server_internal(t) / PSU_efficiency
P_IT(t) = n_servers * P_server_input(t)
P_facility(t) = P_IT(t) * PUE
S(t) = P_facility(t) / power_factor
Q(t) = sqrt(max(S(t)^2 - P_facility(t)^2, 0))

Facility-level outputs use MW, MVA, and MVAR.
"""

OUTPUT_CONTRACT = """
Required function:

    def generate_load_profile(spec: DataCenterSpec) -> pandas.DataFrame

Required columns:
    time_seconds, gpu_utilization, gpu_power_w, server_power_w,
    it_power_mw, facility_power_mw, apparent_power_mva, reactive_power_mvar

Required CLI (CodeExecutor runs exactly):
    python baseline.py --spec spec.json --output outputs/load_profile.csv

Use argparse. Do NOT use sys.argv[1] for the path (that would be the string
"--spec" and fail). Copy this pattern:

    import argparse
    from pathlib import Path
    from requirements.schema import DataCenterSpec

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
deterministic; training = high/moderate variation; inference = lower/burstier;
mixed = blend; synthetic = generic bounded profile.

If cpu_power_w, memory_power_w, other_server_power_w, or random_seed is null,
you may use 0.0 / 0 only if listed in assumptions_used.
Do not invent GPU, PUE, or power-factor values.
Do not modify trusted project modules.
Do not execute code. Do not decide electrical validity.
"""
