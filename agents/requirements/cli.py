"""Thin REPL for exercising the Requirements Agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.requirements.requirements_agent import RequirementsAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Requirements Agent demo REPL.")
    parser.add_argument("--run-id", default=None, help="Resume or create this run id.")
    parser.add_argument(
        "--runs-dir",
        default="runs",
        type=Path,
        help="Directory that stores run JSON state.",
    )
    parser.add_argument(
        "--message",
        action="append",
        default=[],
        help="Process one message and exit. Repeat for a scripted conversation.",
    )
    parser.add_argument("--models-config", default=None, type=Path)
    return parser.parse_args()


def print_result(result) -> None:
    print(f"status={result.status} run_id={result.state.run_id} rev={result.state.revision_number}")
    if result.questions:
        print("questions:")
        for question in result.questions:
            print(f"  - {question}")
    if result.spec is not None:
        print("spec:")
        for name, value in result.spec.model_dump(mode="json").items():
            if value is not None:
                print(f"  {name}={value}")


def main() -> None:
    args = parse_args()
    agent = RequirementsAgent(
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
        models_config_path=args.models_config,
    )
    if args.message:
        for message in args.message:
            print_result(agent.process(message))
        return

    print(f"Requirements Agent run_id={agent.run_id}")
    print("Enter a requirement. Empty line exits.")
    while True:
        try:
            message = input("> ").strip()
        except EOFError:
            break
        if not message:
            break
        print_result(agent.process(message))


if __name__ == "__main__":
    main()
