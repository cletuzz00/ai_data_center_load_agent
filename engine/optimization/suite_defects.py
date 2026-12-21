"""Detect Designer tests that fail for every distinct candidate."""

from __future__ import annotations

from collections import defaultdict

from engine.executor.models import TestFailure
from engine.optimization.models import CandidateEvaluation, OptimizationConfig, SuiteDefect


def detect_suite_defects(
    evaluations: list[CandidateEvaluation],
    config: OptimizationConfig,
) -> list[SuiteDefect]:
    """Return tests that look like suite defects rather than candidate bugs.

    A test is a suite defect when every distinct candidate that produced a
    profile and passed electrical validation still failed that same test, and
    the failure origin is the test harness (or assertion, with a higher bar).
    """
    eligible = [
        e
        for e in evaluations
        if e.execution_result is not None
        and e.execution_result.load_profile_path
        and e.electrical_validation is not None
        and e.electrical_validation.passed
        and e.duplicate_profile_of is None
    ]
    if len(eligible) < config.suite_defect_min_candidates:
        return []

    by_test: dict[str, list[tuple[str, TestFailure]]] = defaultdict(list)
    for evaluation in eligible:
        execution = evaluation.execution_result
        assert execution is not None
        for failure in execution.test_failures:
            if failure.origin == "candidate":
                continue
            by_test[failure.test_id].append((evaluation.candidate_id, failure))

    defects: list[SuiteDefect] = []
    n_eligible = len(eligible)
    eligible_ids = {e.candidate_id for e in eligible}
    for test_id, hits in by_test.items():
        failed_ids = {cid for cid, _ in hits}
        if failed_ids != eligible_ids:
            continue
        sample = hits[0][1]
        if sample.origin == "test_harness":
            if n_eligible < config.suite_defect_min_candidates:
                continue
        elif sample.origin == "assertion":
            min_n = config.suite_defect_assertion_min_candidates
            if min_n <= 0 or n_eligible < min_n:
                continue
        else:
            continue
        defects.append(
            SuiteDefect(
                test_id=test_id,
                origin=sample.origin,  # type: ignore[arg-type]
                error_type=sample.error_type,
                message=sample.message,
                failed_candidate_ids=sorted(failed_ids),
            )
        )
    return defects


def defect_messages(defects: list[SuiteDefect]) -> list[str]:
    """Human-readable repair hints for the Designer prompt."""
    messages: list[str] = []
    for defect in defects:
        origin = defect.origin
        messages.append(
            f"Test {defect.test_id} failed for every electrically-valid candidate "
            f"({', '.join(defect.failed_candidate_ids)}). "
            f"origin={origin}; error_type={defect.error_type}; "
            f"message={defect.message[:400]}. "
            "Fix the test (paths, fixtures, column names, assertions) — "
            "do not weaken the electrical contract."
        )
    return messages
