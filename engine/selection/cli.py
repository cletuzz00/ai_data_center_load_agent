"""CLI: print a stored SelectionResult."""

from __future__ import annotations

import argparse
from pathlib import Path

from engine.selection.reporting import build_selection_report, format_comparison_table
from engine.selection.storage import load_selection_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print a stored SelectionResult (runs/<run_id>/selection/<id>)"
    )
    parser.add_argument("--runs-dir", default="runs", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--selection-id", required=True)
    return parser.parse_args()


def print_selection(result) -> None:
    print(f"run_id={result.run_id}")
    print(f"selection_id={result.selection_id}")
    print(f"optimization_id={result.optimization_id}")
    print(f"status={result.status}")
    print(f"policy_version={result.policy_version}")
    print(f"policy_hash={result.policy_hash}")
    print()
    print(
        format_comparison_table(result.eligibility_results, result.comparison_records)
    )
    print()
    if result.selected_candidate_id:
        print(f"selected={result.selected_candidate_id}")
    else:
        print("selected=none")
    if result.best_diagnostic_candidate_id:
        print(f"best_diagnostic={result.best_diagnostic_candidate_id}")
    print(f"reason={result.selection_reason}")


def main() -> None:
    args = parse_args()
    result = load_selection_result(
        str(args.runs_dir),
        args.run_id,
        args.selection_id,
    )
    print_selection(result)
    print()
    print(build_selection_report(result))


if __name__ == "__main__":
    main()
