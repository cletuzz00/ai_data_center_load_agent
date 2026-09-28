"""Deterministic stopping conditions. Stable codes, never LLM decisions."""

from __future__ import annotations

from engine.optimization.models import CandidateEvaluation, OptimizationConfig, StopReason

TERMINAL_SUCCESS_REASONS = frozenset(
    {"MAX_ITERATIONS", "NO_CHANGE_NEEDED", "VALID_CANDIDATE_FOUND"}
)


def stop_before_iteration(
    previous: CandidateEvaluation | None,
    config: OptimizationConfig,
    *,
    consecutive_failures: int,
) -> StopReason | None:
    """Check stop conditions against the most recently evaluated candidate."""
    if consecutive_failures >= config.max_consecutive_failures:
        return "TOO_MANY_CONSECUTIVE_FAILURES"
    if previous is None:
        return None
    if config.stop_when_valid and previous.hard_gate_passed:
        return "VALID_CANDIDATE_FOUND"
    analysis = previous.analysis_result
    if analysis is None or analysis.status != "completed":
        return "ANALYZER_FAILED"
    if (
        config.stop_when_no_change_needed
        and analysis.recommended_next_action == "no_change_needed"
    ):
        return "NO_CHANGE_NEEDED"
    return None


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


def stop_on_repeat(config: OptimizationConfig) -> StopReason | None:
    return "REPEATED_CANDIDATE" if config.stop_on_repeated_candidate else None


def final_status(stop_reason: StopReason) -> str:
    if stop_reason == "PROVENANCE_ERROR":
        return "failed"
    return "completed" if stop_reason in TERMINAL_SUCCESS_REASONS else "stopped_early"
