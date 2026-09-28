"""Eligibility hard gates and provenance checks."""

from __future__ import annotations

from pathlib import Path

from engine.optimization.models import BASELINE_CANDIDATE_ID
from engine.selection.eligibility import check_result_integrity, evaluate_eligibility
from tests.selection_agent.helpers import (
    invalid_electrical_eval,
    make_evaluation,
    make_optimization_result,
    make_spec,
    policy,
    valid_eval,
)


def test_eligible_when_all_gates_pass() -> None:
    spec = make_spec()
    evaluation = valid_eval(spec, "candidate_001", 1)
    result = make_optimization_result(spec, [evaluation])
    elig = evaluate_eligibility(evaluation, result, policy())
    assert elig.eligible is True
    assert elig.exclusion_reasons == []
    assert elig.execution_passed is True
    assert elig.tests_passed is True
    assert elig.electrical_validation_passed is True


def test_execution_failed_excluded() -> None:
    spec = make_spec()
    evaluation = make_evaluation(
        spec,
        candidate_id="candidate_001",
        iteration=1,
        execution_status="program_failed",
        load_profile_path=None,
        electrical_passed=False,
        score=0.0,
    )
    result = make_optimization_result(spec, [evaluation])
    elig = evaluate_eligibility(evaluation, result, policy())
    assert elig.eligible is False
    assert "EXECUTION_FAILED" in elig.exclusion_reasons or "MISSING_LOAD_PROFILE" in elig.exclusion_reasons


def test_missing_load_profile_excluded() -> None:
    spec = make_spec()
    evaluation = make_evaluation(
        spec,
        candidate_id="candidate_001",
        iteration=1,
        execution_status="success",
        load_profile_path=None,
    )
    result = make_optimization_result(spec, [evaluation])
    elig = evaluate_eligibility(evaluation, result, policy())
    assert elig.eligible is False
    assert "MISSING_LOAD_PROFILE" in elig.exclusion_reasons


def test_tests_failed_excluded() -> None:
    spec = make_spec()
    evaluation = make_evaluation(
        spec,
        candidate_id="candidate_001",
        iteration=1,
        execution_status="tests_failed",
        electrical_passed=True,
        score=100.0,
    )
    result = make_optimization_result(spec, [evaluation])
    elig = evaluate_eligibility(evaluation, result, policy())
    assert elig.eligible is False
    assert "TESTS_FAILED" in elig.exclusion_reasons


def test_electrical_fail_excluded_even_with_high_score() -> None:
    spec = make_spec()
    evaluation = invalid_electrical_eval(spec, "candidate_001", 1, score=99.0)
    result = make_optimization_result(spec, [evaluation])
    elig = evaluate_eligibility(evaluation, result, policy())
    assert elig.eligible is False
    assert "ELECTRICAL_VALIDATION_FAILED" in elig.exclusion_reasons
    assert "BLOCKING_VIOLATIONS" in elig.exclusion_reasons


def test_incomplete_evaluation_excluded() -> None:
    spec = make_spec()
    evaluation = make_evaluation(
        spec,
        candidate_id="candidate_001",
        iteration=1,
        include_electrical=False,
    )
    result = make_optimization_result(spec, [evaluation])
    elig = evaluate_eligibility(evaluation, result, policy())
    assert elig.eligible is False
    assert "INCOMPLETE_EVALUATION" in elig.exclusion_reasons


def test_baseline_disallowed() -> None:
    spec = make_spec()
    evaluation = valid_eval(spec, BASELINE_CANDIDATE_ID, 0)
    result = make_optimization_result(spec, [evaluation])
    elig = evaluate_eligibility(
        evaluation,
        result,
        policy(allow_baseline=False),
    )
    assert elig.eligible is False
    assert "BASELINE_DISALLOWED" in elig.exclusion_reasons


def test_provenance_hash_mismatch() -> None:
    spec = make_spec()
    evaluation = valid_eval(spec, "candidate_001", 1)
    result = make_optimization_result(spec, [evaluation])
    result.candidate_hashes["candidate_001"] = "0" * 64
    elig = evaluate_eligibility(evaluation, result, policy())
    assert elig.eligible is False
    assert "PROVENANCE_MISMATCH" in elig.exclusion_reasons


def test_provenance_execution_id_mismatch() -> None:
    spec = make_spec()
    evaluation = make_evaluation(
        spec,
        candidate_id="candidate_001",
        iteration=1,
        mismatch_execution_ids=True,
    )
    result = make_optimization_result(spec, [evaluation])
    elig = evaluate_eligibility(evaluation, result, policy())
    assert elig.eligible is False
    assert "PROVENANCE_MISMATCH" in elig.exclusion_reasons


def test_on_disk_hash_mismatch(tmp_path: Path) -> None:
    spec = make_spec()
    evaluation = valid_eval(spec, "candidate_001", 1)
    result = make_optimization_result(spec, [evaluation], run_id="disk-run")
    candidate_path = (
        tmp_path / "disk-run" / "candidates" / "candidate_001" / "candidate.py"
    )
    candidate_path.parent.mkdir(parents=True)
    candidate_path.write_text("tampered source", encoding="utf-8")
    elig = evaluate_eligibility(
        evaluation,
        result,
        policy(),
        runs_dir=tmp_path,
    )
    assert elig.eligible is False
    assert "PROVENANCE_MISMATCH" in elig.exclusion_reasons


def test_result_integrity_empty_evaluations() -> None:
    spec = make_spec()
    result = make_optimization_result(spec, [])
    assert check_result_integrity(result, spec) is not None


def test_result_integrity_spec_mismatch() -> None:
    spec = make_spec()
    other = make_spec(site_capacity_mw=50)
    evaluation = valid_eval(spec, "baseline", 0)
    result = make_optimization_result(spec, [evaluation])
    assert check_result_integrity(result, other) is not None
