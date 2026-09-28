"""Demo CLI: design tests without executing baseline.py."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from agents.designer.agent import DesignerAgent
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec


def example_spec() -> DataCenterSpec:
    return DataCenterSpec(
        site_capacity_mw=100,
        number_of_servers=10_000,
        gpus_per_server=8,
        gpu_idle_w=100,
        gpu_max_w=700,
        cpu_power_w=300,
        memory_power_w=150,
        other_server_power_w=100,
        psu_efficiency=0.95,
        pue=1.2,
        power_factor=0.95,
        workload_type="training",
        duration_hours=24,
        timestep_seconds=60,
        random_seed=42,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Designer Agent demo (no execution).")
    parser.add_argument("--run-id", default="designer-demo")
    parser.add_argument("--runs-dir", default="runs", type=Path)
    parser.add_argument("--models-config", default=None, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = example_spec()
    digest = spec_hash(spec)
    programmer = ProgrammerResult(
        run_id=args.run_id,
        generation_id="generation_001",
        status="generated",
        source_code="def generate_load_profile(spec):\n    return None\n",
        output_file="baseline.py",
        generation_metadata={"spec_hash": digest, "spec_revision": 1},
        entrypoint="generate_load_profile",
    )
    agent = DesignerAgent(
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
        models_config_path=args.models_config,
    )
    result = agent.design(spec, programmer, programmer.source_code)
    print(f"spec_hash={result.spec_hash}")
    print(f"design_id={result.design_id}")
    print(f"status={result.status}")
    print("categories:")
    for case in result.test_plan.tests:
        print(f"  - {case.category}: {case.name}")
    print("files:")
    for path in result.generated_test_files:
        print(f"  - {path}")
        if path.endswith(".py"):
            ast.parse(Path(path).read_text(encoding="utf-8"))
    print("syntax=valid")
    print("executed=false")


if __name__ == "__main__":
    main()
