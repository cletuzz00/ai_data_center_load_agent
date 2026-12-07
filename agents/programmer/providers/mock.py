"""Deterministic Programmer LLM for tests. No network."""

from __future__ import annotations

from agents.programmer.models import ProgrammerGeneration

BASELINE_SOURCE = '''"""Generated baseline AI data-center electrical load model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine.electrical.agent_profile import build_agent_profile
from engine.electrical.workload import generate_ar1_utilization
from agents.requirements.schema import DataCenterSpec

WORKLOAD_BANDS = {
    "training": (0.70, 0.95),
    "inference": (0.20, 0.70),
    "mixed": (0.35, 0.90),
    "synthetic": (0.10, 0.90),
}


def generate_load_profile(spec: DataCenterSpec) -> pd.DataFrame:
    seed = spec.random_seed if spec.random_seed is not None else 0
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
    return build_agent_profile(spec, utilization)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", default="outputs/load_profile.csv")
    args = parser.parse_args()
    spec = DataCenterSpec.model_validate_json(Path(args.spec).read_text(encoding="utf-8"))
    frame = generate_load_profile(spec)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)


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
        explanation="Generate seeded coarse utilization and return the trusted electrical profile.",
        dependencies=["numpy", "pandas", "engine.electrical", "agents.requirements"],
        assumptions_used=[
            "cpu_power_w defaults to 0.0 when null",
            "memory_power_w defaults to 0.0 when null",
            "other_node_power_w defaults to 0.0 when null",
            "random_seed defaults to 0 when null",
            "cooling_fraction_of_overhead uses config/facility_defaults.yaml when null",
        ],
        warnings=[],
        expected_outputs=["outputs/load_profile.csv"],
        entrypoint="generate_load_profile",
    )
