"""Demo CLI: generate baseline.py without executing it."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from agents.programmer.agent import ProgrammerAgent
from agents.programmer.fingerprint import spec_hash
from agents.programmer.prompt_builder import build_programmer_prompt
from agents.requirements.schema import DataCenterSpec


def example_spec() -> DataCenterSpec:
    return DataCenterSpec(
        site_capacity_mw=100,
        number_of_nodes=10_000,
        gpus_per_node=8,
        gpu_idle_w=100,
        gpu_max_w=700,
        cpu_power_w=300,
        memory_power_w=150,
        other_node_power_w=100,
        psu_efficiency=0.95,
        pue=1.2,
        power_factor=0.95,
        workload_type="training",
        duration_hours=24,
        timestep_seconds=60,
        random_seed=42,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Programmer Agent demo (no execution).")
    parser.add_argument("--run-id", default="programmer-demo")
    parser.add_argument("--runs-dir", default="runs", type=Path)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--models-config", default=None, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = example_spec()
    prompt = build_programmer_prompt(spec)
    agent = ProgrammerAgent(
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
        models_config_path=args.models_config,
    )
    result = agent.generate(spec, regenerate=args.regenerate)
    print("spec:")
    for name, value in spec.model_dump(mode="json").items():
        if value is not None:
            print(f"  {name}={value}")
    print(f"spec_hash={spec_hash(spec)}")
    print("prompt headings:")
    for line in prompt.splitlines():
        if line.startswith("### "):
            print(f"  {line}")
    print(f"status={result.status}")
    print(f"generation_id={result.generation_id}")
    print(f"output_file={result.output_file}")
    print(f"entrypoint={result.entrypoint}")
    ast.parse(result.source_code)
    print("syntax=valid")
    print("executed=false")


if __name__ == "__main__":
    main()
