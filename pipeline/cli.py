"""CLI: run the agent pipeline. Uses factory (real LLM when config says so)."""

from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.models import PipelineResult
from pipeline.orchestrator import Pipeline
from programmer.fingerprint import spec_hash


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Requirements → Programmer → Designer → CodeExecutor (Ollama via config/models.yaml)"
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--runs-dir", default="runs", type=Path)
    parser.add_argument("--models-config", default=None, type=Path)
    parser.add_argument(
        "--message",
        action="append",
        default=[],
        help="Process one user message. Repeat to continue a conversation.",
    )
    return parser.parse_args()


def print_pipeline(result: PipelineResult) -> None:
    print(f"status={result.status}")
    print(f"run_id={result.run_id}")
    if result.questions:
        print("questions:")
        for question in result.questions:
            print(f"  - {question}")
    if result.spec is not None:
        print(f"spec_hash={spec_hash(result.spec)}")
    if result.programmer_result is not None:
        print(f"generation_id={result.programmer_result.generation_id}")
        print(f"output_file={result.programmer_result.output_file}")
    if result.designer_result is not None:
        print(f"design_id={result.designer_result.design_id}")
        for path in result.designer_result.generated_test_files:
            print(f"  test_file={path}")
    if result.execution_result is not None:
        print(f"execution_id={result.execution_result.execution_id}")
        print(f"load_profile_path={result.execution_result.load_profile_path}")
        print(f"tests_passed={result.execution_result.tests_passed}")
        print(f"tests_failed={result.execution_result.tests_failed}")
    executed = result.execution_result is not None
    print(f"executed={str(executed).lower()}")


def main() -> None:
    args = parse_args()
    pipeline = Pipeline(
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
        models_config_path=args.models_config,
    )
    if args.message:
        print_pipeline(pipeline.run(args.message))
        return

    print(f"Pipeline run_id={pipeline.run_id}")
    print("Enter a requirement. Empty line exits.")
    while True:
        try:
            message = input("> ").strip()
        except EOFError:
            break
        if not message:
            break
        requirements = pipeline.process_requirements(message)
        if requirements.status != "ready_for_programming":
            print(f"status={requirements.status}")
            for question in requirements.questions:
                print(f"  - {question}")
            continue
        print_pipeline(pipeline.continue_from_ready(requirements))
        break


if __name__ == "__main__":
    main()
