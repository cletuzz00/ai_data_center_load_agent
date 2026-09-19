"""Demo CLI: execute mock programmer + designer artifacts in isolation."""

from __future__ import annotations

import argparse
from pathlib import Path

from designer.agent import DesignerAgent
from designer.providers.mock import MockDesignerLLM
from executor.config import ExecutorConfig
from executor.executor import CodeExecutor
from programmer.agent import ProgrammerAgent
from programmer.providers.mock import MockProgrammerLLM
from requirements.schema import DataCenterSpec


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
        duration_hours=1,
        timestep_seconds=60,
        random_seed=42,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CodeExecutor demo (subprocess only).")
    parser.add_argument("--run-id", default="executor-demo")
    parser.add_argument("--runs-dir", default="runs", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = example_spec()
    programmer = ProgrammerAgent(
        llm=MockProgrammerLLM(),
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
    )
    programmer_result = programmer.generate(spec)
    designer = DesignerAgent(
        llm=MockDesignerLLM(),
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
    )
    designer_result = designer.design(spec, programmer_result, programmer_result.source_code)
    executor = CodeExecutor(
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
        config=ExecutorConfig(
            program_timeout_seconds=60,
            test_timeout_seconds=60,
            max_log_chars=20_000,
        ),
    )
    result = executor.execute(spec, programmer_result, designer_result)
    print(f"status={result.status}")
    print(f"execution_id={result.execution_id}")
    print(f"spec_hash={result.spec_hash}")
    print(f"baseline_generation_id={result.baseline_generation_id}")
    print(f"design_id={result.design_id}")
    print(f"program_return_code={result.program_return_code}")
    print(f"test_return_code={result.test_return_code}")
    print(f"tests_collected={result.tests_collected}")
    print(f"tests_passed={result.tests_passed}")
    print(f"tests_failed={result.tests_failed}")
    print(f"load_profile_path={result.load_profile_path}")
    print("artifacts:")
    for path in result.output_artifacts:
        print(f"  - {path}")
    print(f"executed={str(bool(executor.commands)).lower()}")


if __name__ == "__main__":
    main()
