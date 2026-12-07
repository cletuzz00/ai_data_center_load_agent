"""Deterministic Programmer LLM for tests. No network."""

from __future__ import annotations

from agents.programmer.models import ProgrammerGeneration

BASELINE_SOURCE = '''"""Generated baseline AI data-center electrical load model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.electrical.facility import (
    apparent_power_va,
    it_power_w,
    overhead_breakdown_w,
    reactive_power_var,
)
from engine.electrical.gpu import gpu_power_w
from engine.electrical.node import node_input_power_w, node_internal_power_w
from engine.electrical.workload import generate_ar1_utilization
from agents.requirements.schema import DataCenterSpec

WATTS_PER_MW = 1_000_000.0

WORKLOAD_BANDS = {
    "training": (0.70, 0.95),
    "inference": (0.20, 0.70),
    "mixed": (0.35, 0.90),
    "synthetic": (0.10, 0.90),
}


def generate_load_profile(spec: DataCenterSpec) -> pd.DataFrame:
    seed = spec.random_seed if spec.random_seed is not None else 0
    p_cpu_w = spec.cpu_power_w if spec.cpu_power_w is not None else 0.0
    p_memory_w = spec.memory_power_w if spec.memory_power_w is not None else 0.0
    p_misc_w = spec.other_node_power_w if spec.other_node_power_w is not None else 0.0
    cooling_fraction = (
        spec.cooling_fraction_of_overhead
        if spec.cooling_fraction_of_overhead is not None
        else 0.85
    )
    duration_s = float(spec.duration_hours) * 3600.0
    timestep_s = float(spec.timestep_seconds)
    n_steps = int(round(duration_s / timestep_s))
    rng = np.random.default_rng(seed)
    low, high = WORKLOAD_BANDS[str(spec.workload_type)]
    # Synthetic: shorter correlation (less persistent). Others: facility default tau.
    corr = 300.0 if spec.workload_type == "synthetic" else None
    utilization = generate_ar1_utilization(
        n_steps,
        low=low,
        high=high,
        timestep_seconds=timestep_s,
        rng=rng,
        correlation_seconds=corr,
    )
    p_gpu = gpu_power_w(utilization, spec.gpu_idle_w, spec.gpu_max_w)
    p_internal = node_internal_power_w(
        p_gpu, spec.gpus_per_node, p_cpu_w, p_memory_w, p_misc_w
    )
    p_input = node_input_power_w(p_internal, spec.psu_efficiency)
    p_it = it_power_w(p_input, spec.number_of_nodes)
    p_total, p_cooling, p_aux = overhead_breakdown_w(p_it, spec.pue, cooling_fraction)
    s_va = apparent_power_va(p_total, spec.power_factor)
    q_var = reactive_power_var(p_total, s_va)
    time_seconds = np.arange(n_steps, dtype=np.float64) * timestep_s
    return pd.DataFrame(
        {
            "time_seconds": time_seconds,
            "total_power_mw": p_total / WATTS_PER_MW,
            "it_power_mw": p_it / WATTS_PER_MW,
            "cooling_power_mw": p_cooling / WATTS_PER_MW,
            "auxiliary_power_mw": p_aux / WATTS_PER_MW,
            "gpu_utilization": utilization,
            "gpu_power_w": p_gpu,
            "node_power_w": p_input,
            "apparent_power_mva": s_va / WATTS_PER_MW,
            "reactive_power_mvar": q_var / WATTS_PER_MW,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", default="load_profile.csv")
    args = parser.parse_args()
    spec = DataCenterSpec.model_validate_json(Path(args.spec).read_text(encoding="utf-8"))
    frame = generate_load_profile(spec)
    Path(args.output).write_text(frame.to_csv(index=False), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


class MockProgrammerLLM:
    def __init__(self, generation: ProgrammerGeneration | None = None) -> None:
        self.calls = 0
        self.prompts: list[str] = []
        self._generation = generation or default_generation()

    def generate_program(self, prompt: str) -> ProgrammerGeneration:
        self.calls += 1
        self.prompts.append(prompt)
        return self._generation


def default_generation() -> ProgrammerGeneration:
    return ProgrammerGeneration(
        source_code=BASELINE_SOURCE,
        explanation="Compose trusted electrical APIs with PUE overhead split.",
        dependencies=["numpy", "pandas", "electrical", "requirements"],
        assumptions_used=[
            "cpu_power_w defaults to 0.0 when null",
            "memory_power_w defaults to 0.0 when null",
            "other_node_power_w defaults to 0.0 when null",
            "random_seed defaults to 0 when null",
            "cooling_fraction_of_overhead defaults to documented facility default 0.85 when null",
        ],
        warnings=[],
        expected_outputs=["load_profile.csv"],
        entrypoint="generate_load_profile",
    )
