"""CLI: report an OptimizationResult. Deterministic facts stay apart from LLM opinions."""

from __future__ import annotations

import argparse
from pathlib import Path

from engine.optimization.history import load_optimization_result
from engine.optimization.models import CandidateEvaluation, OptimizationResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print a stored OptimizationResult (runs/<run_id>/optimization/<id>)"
    )
    parser.add_argument("--runs-dir", default="runs", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--optimization-id", required=True)
    return parser.parse_args()


def _tests_cell(evaluation: CandidateEvaluation) -> str:
    execution = evaluation.execution_result
    if execution is None:
        return "n/a"
    if execution.status == "success":
        passed = execution.tests_passed
        return "PASS" if passed is None else f"PASS ({passed})"
    return f"FAIL ({execution.status})"


def _electrical_cell(evaluation: CandidateEvaluation) -> str:
    electrical = evaluation.electrical_validation
    if electrical is None:
        return "n/a"
    return "PASS" if electrical.passed else "FAIL"


def format_table(result: OptimizationResult) -> str:
    header = (
        f"{'Candidate':<16}{'Tests':<16}{'Electrical':<12}{'Score':<9}{'Judge':<28}"
        f"{'HardGate':<10}"
    )
    lines = [header, "-" * len(header)]
    for evaluation in result.evaluations:
        score = evaluation.objective.electrical_score
        lines.append(
            f"{evaluation.candidate_id:<16}"
            f"{_tests_cell(evaluation):<16}"
            f"{_electrical_cell(evaluation):<12}"
            f"{('n/a' if score is None else f'{score:.0f}'):<9}"
            f"{str(evaluation.objective.judge_verdict or 'n/a'):<28}"
            f"{str(evaluation.hard_gate_passed).lower():<10}"
        )
    return "\n".join(lines)


def print_optimization(result: OptimizationResult) -> None:
    print(f"run_id={result.run_id}")
    print(f"optimization_id={result.optimization_id}")
    print(f"status={result.status}")
    print(f"strategy={result.strategy}")
    print(f"iterations_completed={result.iterations_completed}")
    print(f"stop_reason={result.stop_reason}")
    print()
    print(format_table(result))
    print()
    print(f"generated_candidate_ids={result.generated_candidate_ids}")
    print(f"valid_candidate_ids={result.valid_candidate_ids}")
    print(f"failed_candidate_ids={result.failed_candidate_ids}")
    print(f"repeated_candidate_ids={result.repeated_candidate_ids}")
    print("lineage:")
    for candidate_id, source in result.lineage.items():
        print(f"  {source} -> {candidate_id}")
    print("candidate_hashes:")
    for candidate_id, digest in result.candidate_hashes.items():
        print(f"  {candidate_id}={digest[:16]}...")


def main() -> None:
    args = parse_args()
    result = load_optimization_result(
        str(args.runs_dir),
        args.run_id,
        args.optimization_id,
    )
    print_optimization(result)


if __name__ == "__main__":
    main()
