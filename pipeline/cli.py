"""CLI for the demo branch.

Default: Requirements → Feasibility → Programmer → Designer → Executor →
Electrical Validator → Judge → Analyzer, then stop (PCoder is never called).
--full runs the complete chain through Finalizer; --oneshot runs the one-shot
path including a single PCoder call.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from engine.objectives.models import ObjectiveSpec
from pipeline.end_to_end import EndToEndRunner
from pipeline.models import EndToEndResult, PipelineResult
from pipeline.orchestrator import Pipeline
from agents.programmer.fingerprint import spec_hash


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Agent pipeline demo: Requirements → … → Analyzer, then stop before "
            "PCoder (default). Use --full for the complete chain through Finalizer, "
            "or --oneshot for the one-shot path with a single PCoder call."
        )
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
    parser.add_argument(
        "--target-mw",
        type=float,
        default=None,
        help="ObjectiveSpec.target_total_power_mw (MW).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Override OptimizationConfig.max_iterations.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--full",
        action="store_true",
        help="Run the complete chain: optimization loop, selection, summary, final package.",
    )
    mode.add_argument(
        "--oneshot",
        action="store_true",
        help="Run one-shot Pipeline including a single PCoder call (no optimization / Finalizer).",
    )
    return parser.parse_args()


def _objective_from_args(args: argparse.Namespace) -> ObjectiveSpec | None:
    if args.target_mw is None:
        return None
    return ObjectiveSpec(
        target_total_power_mw=args.target_mw,
        field_sources={"target_total_power_mw": "user_confirmed"},
    )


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
    if result.electrical_validation_result is not None:
        ev = result.electrical_validation_result
        print(f"electrical_validation_status={ev.status}")
        print(f"electrical_validation_passed={ev.passed}")
        print(f"electrical_validation_score={ev.score}")
        print(f"validation_id={ev.validation_id}")
    if result.judge_assessment is not None:
        ja = result.judge_assessment
        print(f"judge_status={ja.status}")
        print(f"judge_verdict={ja.verdict}")
        print(f"judge_id={ja.judge_id}")
        print(f"judge_confidence={ja.confidence}")
    if result.analysis_result is not None:
        ar = result.analysis_result
        print(f"analysis_status={ar.status}")
        print(f"candidate_state={ar.candidate_state}")
        print(f"recommended_next_action={ar.recommended_next_action}")
        print(f"analysis_id={ar.analysis_id}")
    if result.pcoder_result is not None:
        pr = result.pcoder_result
        print(f"pcoder_status={pr.status}")
        print(f"candidate_id={pr.candidate_id}")
        print(f"pcoder_generation_id={pr.generation_id}")
        if pr.output_file:
            print(f"pcoder_output_file={pr.output_file}")
    if result.error_reason:
        print(f"error_reason={result.error_reason}")
    executed = result.execution_result is not None
    print(f"executed={str(executed).lower()}")
    if result.stopped_before is not None:
        _print_demo_summary(result)


def _print_demo_summary(result: PipelineResult) -> None:
    """Compact block for the demo path: what was produced and what the agents concluded."""
    print()
    print("---- baseline result (stopped before PCoder) ----")
    if result.execution_result is not None and result.execution_result.load_profile_path:
        print(f"load_profile_csv={result.execution_result.load_profile_path}")
    if result.execution_result is not None:
        ex = result.execution_result
        print(f"tests={ex.tests_passed or 0} passed, {ex.tests_failed or 0} failed")
    if result.electrical_validation_result is not None:
        ev = result.electrical_validation_result
        print(f"electrical_validation={'pass' if ev.passed else 'fail'} (score={ev.score})")
    if result.judge_assessment is not None:
        print(f"judge_verdict={result.judge_assessment.verdict}")
    if result.analysis_result is not None:
        ar = result.analysis_result
        print(f"analyzer_state={ar.candidate_state}")
        print(f"analyzer_next_action={ar.recommended_next_action}")
        if ar.explanation:
            print(f"analyzer_explanation={ar.explanation}")
    print(f"stopped_before={result.stopped_before}")


def print_end_to_end(result: EndToEndResult) -> None:
    print(f"status={result.status}")
    print(f"run_id={result.run_id}")
    if result.questions:
        print("questions:")
        for question in result.questions:
            print(f"  - {question}")
    if result.spec is not None:
        print(f"spec_hash={spec_hash(result.spec)}")
    if result.objective is not None and result.objective.target_total_power_mw is not None:
        print(f"target_mw={result.objective.target_total_power_mw}")
    if result.programmer_result is not None:
        print(f"generation_id={result.programmer_result.generation_id}")
        print(f"output_file={result.programmer_result.output_file}")
    if result.designer_result is not None:
        print(f"design_id={result.designer_result.design_id}")
    if result.optimization_result is not None:
        opt = result.optimization_result
        print(f"optimization_id={opt.optimization_id}")
        print(f"optimization_status={opt.status}")
        print(f"candidates_evaluated={len(opt.evaluations)}")
    if result.selection_result is not None:
        sel = result.selection_result
        print(f"selection_id={sel.selection_id}")
        print(f"selection_status={sel.status}")
        print(f"selected={sel.selected_candidate_id or 'none'}")
        print(f"selection_reason={sel.selection_reason}")
    if result.summary_result is not None:
        print(f"summary_id={result.summary_result.summary_id}")
        print(f"summary_status={result.summary_result.status}")
    if result.finalization_result is not None:
        fin = result.finalization_result
        print(f"finalization_id={fin.finalization_id}")
        print(f"finalization_status={fin.status}")
        print(f"final_directory={fin.final_directory}")
    if result.error_reason:
        print(f"error_reason={result.error_reason}")


def _run_oneshot(args: argparse.Namespace, *, run_pcoder: bool) -> None:
    pipeline = Pipeline(
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
        models_config_path=args.models_config,
        run_pcoder=run_pcoder,
    )
    mode = "oneshot" if run_pcoder else "demo: stop before PCoder"
    if args.target_mw is not None:
        # Only the full chain consumes an ObjectiveSpec; echo it so the demo shows intent.
        print(f"target_mw={args.target_mw} (used by --full only)")
    if args.message:
        print_pipeline(pipeline.run(args.message))
        return

    print(f"Pipeline ({mode}) run_id={pipeline.run_id}")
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


def _run_end_to_end(args: argparse.Namespace) -> None:
    objective = _objective_from_args(args)
    runner = EndToEndRunner(
        runs_dir=str(args.runs_dir),
        run_id=args.run_id,
        models_config_path=args.models_config,
    )
    if args.message:
        print_end_to_end(
            runner.run(
                args.message,
                objective=objective,
                max_iterations=args.max_iterations,
            )
        )
        return

    print(f"Pipeline (end-to-end) run_id={runner.run_id}")
    print("Enter a requirement. Empty line exits.")
    while True:
        try:
            message = input("> ").strip()
        except EOFError:
            break
        if not message:
            break
        requirements = runner.process_requirements(message)
        if requirements.status != "ready_for_programming":
            print(f"status={requirements.status}")
            for question in requirements.questions:
                print(f"  - {question}")
            continue
        print_end_to_end(
            runner.continue_from_ready(
                requirements,
                objective=objective,
                max_iterations=args.max_iterations,
            )
        )
        break


def main() -> None:
    args = parse_args()
    if args.full:
        _run_end_to_end(args)
    elif args.oneshot:
        _run_oneshot(args, run_pcoder=True)
    else:
        _run_oneshot(args, run_pcoder=False)


if __name__ == "__main__":
    main()
