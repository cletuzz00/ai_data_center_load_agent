"""Stopping conditions are deterministic and use stable codes."""

from __future__ import annotations

from engine.optimization.models import CandidateEvaluation
from engine.optimization.stopping import (
    final_status,
    stop_after_failure,
    stop_before_iteration,
    stop_on_repeat,
)
from agents.requirements.storage import utc_now
from tests.optimization_orchestrator.helpers import config, make_spec
from tests.pcoder_agent.helpers import make_analysis


def _evaluation(
    *,
    hard_gate_passed: bool = False,
    next_action: str = "repair_candidate",
    analysis_status: str = "completed",
    include_analysis: bool = True,
) -> CandidateEvaluation:
    spec = make_spec()
    analysis = None
    if include_analysis:
        analysis = make_analysis(spec).model_copy(
            update={
                "status": analysis_status,
                "recommended_next_action": next_action,
            }
        )
    return CandidateEvaluation(
        candidate_id="candidate_001",
        candidate_hash="a" * 64,
        iteration=1,
        evaluation_id="evaluation_001",
        analysis_result=analysis,
        hard_gate_passed=hard_gate_passed,
        evaluation_status="completed",
        created_at=utc_now(),
    )


def test_no_stop_before_baseline() -> None:
    assert stop_before_iteration(None, config(), consecutive_failures=0) is None


def test_consecutive_failures_take_priority() -> None:
    reason = stop_before_iteration(
        _evaluation(),
        config(max_consecutive_failures=2),
        consecutive_failures=2,
    )
    assert reason == "TOO_MANY_CONSECUTIVE_FAILURES"


def test_stop_when_valid_is_configurable() -> None:
    evaluation = _evaluation(hard_gate_passed=True, next_action="improve_candidate")
    assert (
        stop_before_iteration(
            evaluation,
            config(stop_when_valid=True),
            consecutive_failures=0,
        )
        == "VALID_CANDIDATE_FOUND"
    )
    assert (
        stop_before_iteration(
            evaluation,
            config(stop_when_valid=False),
            consecutive_failures=0,
        )
        is None
    )


def test_stop_when_no_change_needed_is_configurable() -> None:
    evaluation = _evaluation(next_action="no_change_needed")
    assert (
        stop_before_iteration(
            evaluation,
            config(stop_when_no_change_needed=True),
            consecutive_failures=0,
        )
        == "NO_CHANGE_NEEDED"
    )
    assert (
        stop_before_iteration(
            evaluation,
            config(stop_when_no_change_needed=False),
            consecutive_failures=0,
        )
        is None
    )


def test_missing_or_failed_analysis_stops() -> None:
    assert (
        stop_before_iteration(
            _evaluation(include_analysis=False),
            config(),
            consecutive_failures=0,
        )
        == "ANALYZER_FAILED"
    )
    assert (
        stop_before_iteration(
            _evaluation(analysis_status="analysis_error"),
            config(),
            consecutive_failures=0,
        )
        == "ANALYZER_FAILED"
    )


def test_failure_threshold_codes() -> None:
    cfg = config(max_consecutive_failures=2)
    assert stop_after_failure(cfg, consecutive_failures=1, pcoder_failed=True) is None
    assert (
        stop_after_failure(cfg, consecutive_failures=2, pcoder_failed=True)
        == "TOO_MANY_CONSECUTIVE_FAILURES"
    )
    single = config(max_consecutive_failures=1)
    assert (
        stop_after_failure(single, consecutive_failures=1, pcoder_failed=True)
        == "PCODER_FAILED"
    )
    assert (
        stop_after_failure(single, consecutive_failures=1, pcoder_failed=False)
        == "TOO_MANY_CONSECUTIVE_FAILURES"
    )


def test_repeat_policy() -> None:
    assert stop_on_repeat(config(stop_on_repeated_candidate=True)) == "REPEATED_CANDIDATE"
    assert stop_on_repeat(config(stop_on_repeated_candidate=False)) is None


def test_final_status_mapping() -> None:
    assert final_status("MAX_ITERATIONS") == "completed"
    assert final_status("NO_CHANGE_NEEDED") == "completed"
    assert final_status("VALID_CANDIDATE_FOUND") == "completed"
    assert final_status("REPEATED_CANDIDATE") == "stopped_early"
    assert final_status("PCODER_FAILED") == "stopped_early"
    assert final_status("PROVENANCE_ERROR") == "failed"


def test_max_iterations_must_be_positive() -> None:
    import pytest

    with pytest.raises(ValueError, match="max_iterations must be >= 1"):
        config(max_iterations=0)
    with pytest.raises(ValueError, match="max_consecutive_failures must be >= 1"):
        config(max_consecutive_failures=0)
