"""OptimizationOrchestrator acceptance tests A-T. Mock providers only, no network."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agents.analyzer.providers.mock import MockAnalyzerLLM
from agents.judge.providers.mock import MockJudgeLLM, default_successful_response
from engine.optimization.history import load_optimization_result
from engine.optimization.models import BASELINE_CANDIDATE_ID
from agents.pcoder.hashing import sha256_text
from agents.programmer.providers.mock import BASELINE_SOURCE
from tests.optimization_orchestrator.helpers import (
    ExecutionScript,
    ScriptedExecutor,
    ScriptedValidator,
    SequencePCoderLLM,
    ValidationScript,
    all_pass,
    baseline_copy_generation,
    capacity_failure,
    config,
    generation,
    make_baseline,
    make_designer,
    make_harness,
    make_spec,
    malformed_generation,
    ramp_failure,
    variant_source,
)


def _judge_llm(verdicts: list[str]) -> MockJudgeLLM:
    canned = []
    for verdict in verdicts:
        response = default_successful_response()
        canned.append(response.model_copy(update={"proposed_verdict": verdict}))
    return MockJudgeLLM(canned=canned)


# --- TEST A - baseline evaluation ---
def test_a_baseline_is_iteration_zero_evaluated_once(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator([capacity_failure(), capacity_failure()]),
        pcoder_llm=SequencePCoderLLM([generation("A")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=1),
    )
    baseline_evaluations = [
        e for e in result.evaluations if e.candidate_id == BASELINE_CANDIDATE_ID
    ]
    assert len(baseline_evaluations) == 1
    assert baseline_evaluations[0].iteration == 0
    assert result.baseline_candidate_id == BASELINE_CANDIDATE_ID
    assert [call[0] for call in harness.executor.calls] == ["baseline", "candidate_001"]


# --- TEST B - one successful iteration ---
def test_b_one_successful_iteration(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator([capacity_failure(), all_pass()]),
        pcoder_llm=SequencePCoderLLM([generation("B")]),
        judge_llm=_judge_llm(["needs_improvement", "acceptable"]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=1),
    )
    assert [e.candidate_id for e in result.evaluations] == ["baseline", "candidate_001"]
    assert result.evaluations[0].hard_gate_passed is False
    assert result.evaluations[1].hard_gate_passed is True
    assert result.evaluations[1].iteration == 1
    assert result.generated_candidate_ids == ["candidate_001"]
    assert harness.log == [
        "executor:baseline",
        "validator:execution_001",
        "pcoder:1",
        "executor:candidate_001",
        "validator:execution_002",
    ]


# --- TEST C - max iterations ---
def test_c_max_iterations(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([generation("C1"), generation("C2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2),
    )
    assert result.stop_reason == "MAX_ITERATIONS"
    assert result.status == "completed"
    assert result.iterations_completed == 2
    assert result.generated_candidate_ids == ["candidate_001", "candidate_002"]
    assert result.valid_candidate_ids == []


# --- TEST D - stop when valid ---
def test_d_stop_when_valid(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator([capacity_failure(), all_pass()]),
        pcoder_llm=SequencePCoderLLM([generation("D1"), generation("D2")]),
        judge_llm=_judge_llm(["needs_improvement", "acceptable"]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=3, stop_when_valid=True),
    )
    assert result.stop_reason == "VALID_CANDIDATE_FOUND"
    assert result.generated_candidate_ids == ["candidate_001"]
    assert harness.pcoder_llm.calls == 1
    assert result.valid_candidate_ids == ["candidate_001"]


# --- TEST E - continue after valid ---
def test_e_continue_after_valid(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator([capacity_failure(), all_pass(), all_pass()]),
        pcoder_llm=SequencePCoderLLM([generation("E1"), generation("E2")]),
        judge_llm=_judge_llm(
            ["needs_improvement", "acceptable_with_concerns", "acceptable_with_concerns"]
        ),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2, stop_when_valid=False),
    )
    assert result.stop_reason == "MAX_ITERATIONS"
    assert result.generated_candidate_ids == ["candidate_001", "candidate_002"]
    assert result.valid_candidate_ids == ["candidate_001", "candidate_002"]


# --- TEST F - repeated candidate ---
def test_f_repeated_candidate(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([baseline_copy_generation()]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=3, stop_on_repeated_candidate=True),
    )
    assert result.stop_reason == "REPEATED_CANDIDATE"
    assert result.status == "stopped_early"
    assert result.repeated_candidate_ids == ["candidate_001"]
    assert result.generated_candidate_ids == []
    # Identical source is never re-evaluated.
    assert [call[0] for call in harness.executor.calls] == ["baseline"]
    assert result.generations[0].repeated_of_candidate_id == BASELINE_CANDIDATE_ID
    assert result.generations[0].candidate_hash == sha256_text(BASELINE_SOURCE)


# --- TEST G - PCoder failure ---
def test_g_pcoder_failure(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([malformed_generation()]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=3, max_consecutive_failures=1),
    )
    assert result.stop_reason == "PCODER_FAILED"
    assert result.status == "stopped_early"
    assert result.generations[0].status == "generation_failed"
    assert result.generations[0].error_reason is not None
    assert len(result.evaluations) == 1
    assert result.generated_candidate_ids == []


def test_g2_repeated_pcoder_failures_hit_threshold(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM(default=malformed_generation()),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=5, max_consecutive_failures=2),
    )
    assert result.stop_reason == "TOO_MANY_CONSECUTIVE_FAILURES"
    assert harness.pcoder_llm.calls == 2


# --- TEST H - execution failure ---
def test_h_execution_failure_skips_equation_checks(tmp_path: Path) -> None:
    spec = make_spec()
    executor = ScriptedExecutor(
        [ExecutionScript(status="program_failed", has_profile=False)],
        default=ExecutionScript(),
    )
    harness = make_harness(
        tmp_path,
        executor=executor,
        validator=ScriptedValidator(default=all_pass()),
        pcoder_llm=SequencePCoderLLM([generation("H")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=1),
    )
    baseline_eval = result.evaluations[0]
    assert baseline_eval.evaluation_status == "execution_failed"
    assert baseline_eval.hard_gate_passed is False
    electrical = baseline_eval.electrical_validation
    assert electrical is not None
    assert electrical.status == "validation_error"
    assert electrical.checks_total == 0
    assert harness.validator.missing_profile_calls == ["execution_001"]
    # Analyzer still diagnoses the execution failure, so PCoder can repair it.
    analysis = baseline_eval.analysis_result
    assert analysis is not None
    assert analysis.status == "completed"
    assert analysis.candidate_state == "execution_failure"
    assert harness.pcoder_llm.calls == 1


# --- TEST I - validator failure ---
def test_i_validation_error_records_evidence(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=ValidationScript(status="validation_error")),
        pcoder_llm=SequencePCoderLLM([generation("I")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=1),
    )
    baseline_eval = result.evaluations[0]
    assert baseline_eval.evaluation_status == "validation_failed"
    assert baseline_eval.hard_gate_passed is False
    analysis = baseline_eval.analysis_result
    assert analysis is not None
    assert analysis.status == "completed"
    assert analysis.evidence_summary.electrical_passed is False


def test_i2_validator_exception_is_recorded(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(raise_error=RuntimeError("validator exploded")),
        pcoder_llm=SequencePCoderLLM([generation("I2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=1),
    )
    baseline_eval = result.evaluations[0]
    assert baseline_eval.electrical_validation is None
    assert baseline_eval.evaluation_status == "validation_failed"
    assert any("validator exploded" in w for w in baseline_eval.warnings)
    assert baseline_eval.execution_result is not None
    assert result.stop_reason == "ANALYZER_FAILED"
    assert harness.pcoder_llm.calls == 0


# --- TEST J - Judge failure ---
def test_j_judge_failure_preserves_deterministic_results(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=all_pass()),
        pcoder_llm=SequencePCoderLLM([generation("J")]),
        judge_llm=MockJudgeLLM(raise_error=RuntimeError("judge offline")),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=1),
    )
    baseline_eval = result.evaluations[0]
    assert baseline_eval.evaluation_status == "judge_failed"
    execution = baseline_eval.execution_result
    electrical = baseline_eval.electrical_validation
    judge = baseline_eval.judge_assessment
    assert execution is not None and execution.status == "success"
    assert electrical is not None and electrical.passed is True
    assert judge is not None and judge.status == "judge_error"
    # Deterministic gates are untouched by the judge failure.
    assert baseline_eval.hard_gate_passed is True
    assert baseline_eval.analysis_result is not None


def test_j2_judge_disabled_uses_deterministic_assessment(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=all_pass()),
        pcoder_llm=SequencePCoderLLM([generation("J2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=1, run_judge=False),
    )
    baseline_eval = result.evaluations[0]
    assert harness.judge_llm.calls == 0
    judge = baseline_eval.judge_assessment
    assert judge is not None
    assert judge.model_provider == "deterministic"
    assert judge.verdict == "acceptable"
    assert baseline_eval.evaluation_status == "completed"
    assert result.stop_reason == "NO_CHANGE_NEEDED"


# --- TEST K - Analyzer failure falls back so PCoder can continue ---
def test_k_analyzer_failure_uses_deterministic_fallback(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        analyzer_llm=MockAnalyzerLLM(raise_error=RuntimeError("analyzer offline")),
        pcoder_llm=SequencePCoderLLM([generation("K1"), generation("K2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2),
    )
    analysis = result.evaluations[0].analysis_result
    assert analysis is not None
    assert analysis.status == "completed"
    assert analysis.model_provider == "deterministic"
    assert any("deterministic fallback" in w for w in result.evaluations[0].warnings)
    assert result.evaluations[0].evaluation_status == "completed"
    assert harness.pcoder_llm.calls >= 1
    assert result.generated_candidate_ids
    assert result.stop_reason in {"MAX_ITERATIONS", "TOO_MANY_CONSECUTIVE_FAILURES", "REPEATED_CANDIDATE"}


# --- TEST L - provenance mismatch ---
def test_l_provenance_mismatch_fails_safely(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(tmp_path)
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec, spec_hash_override="0" * 64),
        config(max_iterations=2),
    )
    assert result.status == "failed"
    assert result.stop_reason == "PROVENANCE_ERROR"
    assert result.error_reason is not None
    assert harness.executor.calls == []
    assert harness.pcoder_llm.calls == 0
    assert result.evaluations == []


# --- TEST M - iterative lineage ---
def test_m_iterative_lineage(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([generation("M1"), generation("M2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2, strategy="iterative"),
    )
    assert result.lineage == {
        "candidate_001": "baseline",
        "candidate_002": "candidate_001",
    }
    assert [g.source_strategy for g in result.generations] == [
        "baseline",
        "previous_candidate",
    ]
    # candidate_002 was generated from candidate_001 source.
    assert harness.executor.calls[2][1] == variant_source("M2")
    assert result.generations[1].code_source_candidate_id == "candidate_001"
    assert result.generations[1].analysis_source_candidate_id == "candidate_001"


# --- TEST N - independent lineage ---
def test_n_independent_lineage(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([generation("N1"), generation("N2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2, strategy="independent"),
    )
    assert result.lineage == {
        "candidate_001": "baseline",
        "candidate_002": "baseline",
    }
    assert [g.source_strategy for g in result.generations] == ["baseline", "baseline"]
    # Code always comes from baseline; analysis comes from the latest candidate.
    assert result.generations[1].code_source_candidate_id == "baseline"
    assert result.generations[1].analysis_source_candidate_id == "candidate_001"


# --- TEST O - candidate immutability ---
def test_o_candidate_immutability(tmp_path: Path) -> None:
    spec = make_spec()
    observed: dict[str, str] = {}
    candidate_path = tmp_path / "opt-run" / "candidates" / "candidate_001" / "candidate.py"

    def observe(call_index: int) -> None:
        if call_index == 2 and candidate_path.is_file():
            observed["during_second_generation"] = hashlib.sha256(
                candidate_path.read_bytes()
            ).hexdigest()

    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM(
            [generation("O1"), generation("O2")],
            observer=observe,
        ),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2),
    )
    after = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    assert observed["during_second_generation"] == after
    assert after == result.candidate_hashes["candidate_001"]
    assert candidate_path.read_text(encoding="utf-8") == variant_source("O1")


# --- TEST P - baseline immutability ---
def test_p_baseline_immutability(tmp_path: Path) -> None:
    spec = make_spec()
    baseline_path = tmp_path / "opt-run" / "programmer" / "generation_001" / "baseline.py"
    baseline_path.parent.mkdir(parents=True)
    baseline_path.write_text(BASELINE_SOURCE, encoding="utf-8")
    before = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([generation("P1"), generation("P2")]),
    )
    harness.orchestrator.run(
        spec,
        make_baseline(spec, output_file=str(baseline_path)),
        make_designer(spec),
        config(max_iterations=2),
    )
    assert hashlib.sha256(baseline_path.read_bytes()).hexdigest() == before
    assert baseline_path.read_text(encoding="utf-8") == BASELINE_SOURCE


# --- TEST Q - deterministic hard gate ---
def test_q_hard_gate_ignores_judge_opinion(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([generation("Q")]),
        judge_llm=_judge_llm(["acceptable", "acceptable"]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=1),
    )
    baseline_eval = result.evaluations[0]
    assert baseline_eval.hard_gate_passed is False
    judge = baseline_eval.judge_assessment
    assert judge is not None
    # Judge is advisory; deterministic gates override its verdict.
    assert judge.verdict == "invalid_due_to_hard_failure"
    assert result.valid_candidate_ids == []


# --- TEST R - no LLM required for orchestration logic ---
def test_r_full_workflow_offline(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator([capacity_failure(), ramp_failure(), all_pass()]),
        pcoder_llm=SequencePCoderLLM([generation("R1"), generation("R2")]),
        judge_llm=_judge_llm(["needs_improvement", "needs_improvement", "acceptable"]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2),
    )
    assert result.status in {"completed", "stopped_early"}
    assert len(result.evaluations) == 3
    assert result.model_metadata["pcoder_provider"]
    assert [e.objective.electrical_score for e in result.evaluations] == [72.0, 91.0, 100.0]


# --- TEST S - stop reason ---
@pytest.mark.parametrize(
    "overrides",
    [
        {"max_iterations": 1},
        {"max_iterations": 2, "stop_when_valid": True},
        {"max_iterations": 2, "evaluate_baseline": False},
        {"max_iterations": 1, "run_judge": False},
    ],
)
def test_s_every_run_has_one_stable_stop_reason(
    tmp_path: Path,
    overrides: dict[str, object],
) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator([capacity_failure(), all_pass(), all_pass()]),
        pcoder_llm=SequencePCoderLLM([generation("S1"), generation("S2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(**overrides),
    )
    assert result.stop_reason in {
        "MAX_ITERATIONS",
        "NO_CHANGE_NEEDED",
        "REPEATED_CANDIDATE",
        "TOO_MANY_CONSECUTIVE_FAILURES",
        "PCODER_FAILED",
        "ANALYZER_FAILED",
        "VALID_CANDIDATE_FOUND",
        "MANUAL_POLICY_STOP",
        "PROVENANCE_ERROR",
    }
    assert result.status in {"completed", "stopped_early", "failed"}


def test_s2_evaluate_baseline_false_stops_by_policy(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(tmp_path)
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2, evaluate_baseline=False),
    )
    assert result.stop_reason == "MANUAL_POLICY_STOP"
    assert result.evaluations == []
    assert harness.executor.calls == []


# --- TEST T - optimization persistence ---
def test_t_result_round_trip(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([generation("T1"), generation("T2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2),
    )
    reloaded = load_optimization_result(
        str(tmp_path),
        result.run_id,
        result.optimization_id,
    )
    assert reloaded.stop_reason == result.stop_reason
    assert reloaded.lineage == result.lineage
    assert reloaded.candidate_hashes == result.candidate_hashes
    assert [e.candidate_id for e in reloaded.evaluations] == [
        e.candidate_id for e in result.evaluations
    ]
    assert [e.evaluation_id for e in reloaded.evaluations] == [
        e.evaluation_id for e in result.evaluations
    ]
    assert reloaded.config == result.config
    config_path = (
        tmp_path
        / result.run_id
        / "optimization"
        / result.optimization_id
        / "optimization_config.json"
    )
    assert config_path.is_file()
