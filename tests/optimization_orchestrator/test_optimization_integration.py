"""Mocked end-to-end optimization: capacity failure -> ramp failure -> pass -> stop."""

from __future__ import annotations

import hashlib
from pathlib import Path

from engine.optimization.history import OptimizationHistory, load_optimization_result
from agents.programmer.providers.mock import BASELINE_SOURCE
from tests.optimization_orchestrator.helpers import (
    ScriptedValidator,
    SequencePCoderLLM,
    all_pass,
    capacity_failure,
    config,
    generation,
    make_baseline,
    make_designer,
    make_harness,
    make_spec,
    ramp_failure,
    variant_source,
)


def _judge_verdicts() -> list[str]:
    return ["needs_improvement", "needs_improvement", "acceptable"]


def test_full_optimization_flow(tmp_path: Path) -> None:
    spec = make_spec()
    run_id = "integration-run"
    baseline_path = tmp_path / run_id / "programmer" / "generation_001" / "baseline.py"
    baseline_path.parent.mkdir(parents=True)
    baseline_path.write_text(BASELINE_SOURCE, encoding="utf-8")
    baseline_digest_before = hashlib.sha256(baseline_path.read_bytes()).hexdigest()

    candidate_one_path = tmp_path / run_id / "candidates" / "candidate_001" / "candidate.py"
    observed: dict[str, str] = {}

    def observe(call_index: int) -> None:
        if call_index == 2:
            observed["candidate_001_during_second_generation"] = hashlib.sha256(
                candidate_one_path.read_bytes()
            ).hexdigest()

    from agents.judge.providers.mock import MockJudgeLLM, default_successful_response

    judge_llm = MockJudgeLLM(
        canned=[
            default_successful_response().model_copy(update={"proposed_verdict": v})
            for v in _judge_verdicts()
        ]
    )
    harness = make_harness(
        tmp_path,
        run_id=run_id,
        validator=ScriptedValidator([capacity_failure(), ramp_failure(), all_pass()]),
        pcoder_llm=SequencePCoderLLM(
            [generation("capacity_fix"), generation("ramp_fix")],
            observer=observe,
        ),
        judge_llm=judge_llm,
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec, run_id=run_id, output_file=str(baseline_path)),
        make_designer(spec, run_id=run_id),
        config(max_iterations=4, stop_when_valid=True),
    )

    # Exact call order: evaluate, analyze, generate, re-evaluate.
    assert harness.log == [
        "executor:baseline",
        "validator:execution_001",
        "pcoder:1",
        "executor:candidate_001",
        "validator:execution_002",
        "pcoder:2",
        "executor:candidate_002",
        "validator:execution_003",
    ]

    assert result.status == "completed"
    assert result.stop_reason == "VALID_CANDIDATE_FOUND"
    assert result.iterations_completed == 2
    assert result.generated_candidate_ids == ["candidate_001", "candidate_002"]
    assert result.valid_candidate_ids == ["candidate_002"]
    assert result.failed_candidate_ids == ["baseline", "candidate_001"]
    assert result.repeated_candidate_ids == []

    # All three evaluations are preserved, including the regressions.
    assert [(e.candidate_id, e.iteration) for e in result.evaluations] == [
        ("baseline", 0),
        ("candidate_001", 1),
        ("candidate_002", 2),
    ]
    assert [e.objective.electrical_score for e in result.evaluations] == [
        72.0,
        91.0,
        100.0,
    ]
    assert [e.hard_gate_passed for e in result.evaluations] == [False, False, True]
    assert [e.objective.blocking_violation_codes for e in result.evaluations] == [
        ["SITE_CAPACITY_EXCEEDED"],
        ["RAMP_RATE_EXCEEDED"],
        [],
    ]
    assert [e.objective.judge_verdict for e in result.evaluations] == [
        "invalid_due_to_hard_failure",
        "invalid_due_to_hard_failure",
        "acceptable",
    ]
    assert [e.objective.analyzer_next_action for e in result.evaluations] == [
        "repair_candidate",
        "repair_candidate",
        "no_change_needed",
    ]

    # Distinct execution and validation IDs per candidate.
    execution_ids = [e.execution_result.execution_id for e in result.evaluations]  # type: ignore[union-attr]
    validation_ids = [e.electrical_validation.validation_id for e in result.evaluations]  # type: ignore[union-attr]
    analysis_ids = [e.analysis_result.analysis_id for e in result.evaluations]  # type: ignore[union-attr]
    assert len(set(execution_ids)) == 3
    assert len(set(validation_ids)) == 3
    assert len(set(analysis_ids)) == 3

    # Immutability: baseline and candidate_001 untouched; candidate_002 stored.
    assert hashlib.sha256(baseline_path.read_bytes()).hexdigest() == baseline_digest_before
    assert (
        observed["candidate_001_during_second_generation"]
        == hashlib.sha256(candidate_one_path.read_bytes()).hexdigest()
    )
    assert candidate_one_path.read_text(encoding="utf-8") == variant_source("capacity_fix")
    candidate_two_path = tmp_path / run_id / "candidates" / "candidate_002" / "candidate.py"
    assert candidate_two_path.read_text(encoding="utf-8") == variant_source("ramp_fix")

    # Artifacts and history are reconstructable.
    reloaded = load_optimization_result(str(tmp_path), run_id, result.optimization_id)
    assert reloaded.stop_reason == "VALID_CANDIDATE_FOUND"
    assert len(reloaded.evaluations) == 3

    history = OptimizationHistory(str(tmp_path), run_id, result.optimization_id)
    events = [record["event"] for record in history.read()]
    assert events[0] == "OPTIMIZATION_STARTED"
    assert events[-1] == "OPTIMIZATION_COMPLETED"
    for expected in (
        "BASELINE_EVALUATED",
        "ITERATION_STARTED",
        "CANDIDATE_GENERATION_STARTED",
        "CANDIDATE_GENERATED",
        "CANDIDATE_EVALUATION_STARTED",
        "CANDIDATE_EVALUATED",
        "ITERATION_COMPLETED",
        "STOP_CONDITION_MET",
    ):
        assert expected in events
    # History stores IDs and hashes, never source text.
    serialized = "\n".join(str(record) for record in history.read())
    assert "generate_load_profile" not in serialized


def test_independent_strategy_lineage_differs_from_iterative(tmp_path: Path) -> None:
    spec = make_spec()
    results = {}
    for strategy in ("iterative", "independent"):
        harness = make_harness(
            tmp_path / strategy,
            run_id=f"{strategy}-run",
            validator=ScriptedValidator(default=capacity_failure()),
            pcoder_llm=SequencePCoderLLM([generation("one"), generation("two")]),
        )
        results[strategy] = harness.orchestrator.run(
            spec,
            make_baseline(spec, run_id=f"{strategy}-run"),
            make_designer(spec, run_id=f"{strategy}-run"),
            config(max_iterations=2, strategy=strategy),
        )
    assert results["iterative"].lineage == {
        "candidate_001": "baseline",
        "candidate_002": "candidate_001",
    }
    assert results["independent"].lineage == {
        "candidate_001": "baseline",
        "candidate_002": "baseline",
    }
    assert results["iterative"].strategy == "iterative"
    assert results["independent"].strategy == "independent"
