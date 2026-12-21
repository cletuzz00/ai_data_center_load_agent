"""Deterministic stopping conditions. Stable codes, never LLM decisions."""

from __future__ import annotations

from engine.optimization.models import CandidateEvaluation, OptimizationConfig, StopReason

TERMINAL_SUCCESS_REASONS = frozenset(
    {
        "MAX_ITERATIONS",
        "NO_CHANGE_NEEDED",
        "VALID_CANDIDATE_FOUND",
        "ENOUGH_VALID_CANDIDATES",
    }
)


def stop_before_iteration(
    previous: CandidateEvaluation | None,
    config: OptimizationConfig,
    *,
    consecutive_failures: int,
    distinct_valid_count: int | None = None,
) -> StopReason | None:
    """Check stop conditions against the most recently evaluated candidate.

    distinct_valid_count is the number of valid candidates with different load
    profiles so far. When omitted it is taken from ``previous`` alone.
    """
    if consecutive_failures >= config.max_consecutive_failures:
        return "TOO_MANY_CONSECUTIVE_FAILURES"
    if previous is None:
        return None
    valid_count = (
        distinct_valid_count
        if distinct_valid_count is not None
        else int(previous.hard_gate_passed)
    )
    target = config.min_valid_candidates
    if target > 0 and valid_count >= target:
        return "VALID_CANDIDATE_FOUND" if target == 1 else "ENOUGH_VALID_CANDIDATES"
    analysis = previous.analysis_result
    if analysis is None or analysis.status != "completed":
        return "ANALYZER_FAILED"
    if in_variant_mode(config, valid_count):
        # Still collecting distinct valid candidates: the Analyzer saying the
        # latest one needs no change is not a reason to stop.
        return None
    if (
        config.stop_when_no_change_needed
        and analysis.recommended_next_action == "no_change_needed"
    ):
        return "NO_CHANGE_NEEDED"
    return None


def in_variant_mode(config: OptimizationConfig, distinct_valid_count: int) -> bool:
    """True once a valid candidate exists and more distinct ones are wanted."""
    return (
        config.variant_mode_enabled()
        and 1 <= distinct_valid_count < config.min_valid_candidates
    )


def stop_after_failure(
    config: OptimizationConfig,
    *,
    consecutive_failures: int,
    pcoder_failed: bool,
) -> StopReason | None:
    """Return a stop code when the failure threshold is reached, else None."""
    if consecutive_failures < config.max_consecutive_failures:
        return None
    if consecutive_failures > 1:
        return "TOO_MANY_CONSECUTIVE_FAILURES"
    return "PCODER_FAILED" if pcoder_failed else "TOO_MANY_CONSECUTIVE_FAILURES"


def stop_on_repeat(
    config: OptimizationConfig,
    *,
    consecutive_duplicates: int = 1,
) -> StopReason | None:
    """Duplicates have their own budget; they are not counted as failures."""
    if config.stop_on_repeated_candidate:
        return "REPEATED_CANDIDATE"
    if consecutive_duplicates >= config.max_consecutive_duplicates:
        return "REPEATED_CANDIDATE"
    return None


def final_status(stop_reason: StopReason) -> str:
    if stop_reason == "PROVENANCE_ERROR":
        return "failed"
    return "completed" if stop_reason in TERMINAL_SUCCESS_REASONS else "stopped_early"
