"""Stage 2: lexicographic comparison among eligible candidates.

Exact comparison order among ELIGIBLE candidates:

1. Lower objective target error (if prefer_lower_objective_error)
2. Lower workload_fit_error (if prefer_lower_workload_fit_error)
3. Higher plausibility_margin (if prefer_higher_plausibility_margin)
4. Lower measured_best_distance (if prefer_lower_measured_distance)
5. Higher ElectricalValidator.score (if use_electrical_score)
6. Fewer deterministic warnings (if prefer_lower_warning_count)
7. Lower peak capacity utilization percent (if prefer_lower_peak_capacity_utilization)
8. Lower peak ramp MW/min (if prefer_lower_peak_ramp)
9. Lower execution runtime seconds (late tie-break; None sorts last)
10. Optional Judge ordinal (only if use_judge_as_tiebreaker)
11. Ascending candidate_id string (final stable tie-break)

Energy / minimum power is NEVER compared.
Floats within tie_tolerance are treated as equal.
"""

from __future__ import annotations

from engine.optimization.models import CandidateEvaluation
from engine.selection.models import (
    CandidateComparisonRecord,
    CandidateEligibility,
    SelectionPolicy,
)

# Lower ordinal is better when use_judge_as_tiebreaker is enabled.
_JUDGE_ORDINAL = {
    "acceptable": 0,
    "acceptable_with_concerns": 1,
    "needs_improvement": 2,
    "invalid_due_to_hard_failure": 3,
}


def build_comparison_record(
    evaluation: CandidateEvaluation,
    eligibility: CandidateEligibility,
) -> CandidateComparisonRecord:
    """Flatten comparison facts from evaluation + nested electrical metrics."""
    objective = evaluation.objective
    electrical = evaluation.electrical_validation
    metrics = electrical.metrics if electrical is not None else None

    utilization = None
    headroom = None
    energy = objective.facility_energy_mwh
    if metrics is not None:
        utilization = metrics.peak_capacity_utilization_percent
        headroom = metrics.capacity_headroom_mw
        if energy is None:
            energy = metrics.facility_energy_mwh or metrics.total_energy_mwh
        if utilization is None and (
            metrics.peak_facility_power_mw is not None
            and metrics.site_capacity_mw is not None
            and metrics.site_capacity_mw > 0
        ):
            utilization = (
                100.0 * metrics.peak_facility_power_mw / metrics.site_capacity_mw
            )
        elif utilization is None and (
            objective.peak_facility_power_mw is not None
            and objective.site_capacity_mw is not None
            and objective.site_capacity_mw > 0
        ):
            utilization = (
                100.0 * objective.peak_facility_power_mw / objective.site_capacity_mw
            )
    elif (
        objective.peak_facility_power_mw is not None
        and objective.site_capacity_mw is not None
        and objective.site_capacity_mw > 0
    ):
        utilization = (
            100.0 * objective.peak_facility_power_mw / objective.site_capacity_mw
        )

    workload_fit = None if metrics is None else metrics.workload_fit_error
    plaus_margin = None if metrics is None else metrics.plausibility_margin
    measured = evaluation.measured_validation
    measured_distance = None if measured is None else measured.measured_best_distance
    if measured_distance is None and measured is not None and measured.realism_score is not None:
        measured_distance = measured.realism_score.realism_distance

    return CandidateComparisonRecord(
        candidate_id=evaluation.candidate_id,
        eligible=eligibility.eligible,
        electrical_score=objective.electrical_score,
        blocking_violation_count=objective.blocking_violation_count,
        warning_count=objective.warning_count,
        peak_facility_power_mw=objective.peak_facility_power_mw,
        capacity_utilization_percent=utilization,
        capacity_headroom_mw=headroom,
        peak_ramp_mw_per_min=objective.peak_ramp_mw_per_min,
        total_energy_mwh=energy,
        runtime_seconds=objective.execution_runtime_seconds,
        judge_verdict=objective.judge_verdict,
        target_error_percent=objective.target_error_percent,
        target_error_mw=objective.target_error_mw,
        objective_score=objective.objective_score,
        workload_fit_error=workload_fit,
        plausibility_margin=plaus_margin,
        measured_best_distance=measured_distance,
        candidate_hash=evaluation.candidate_hash,
        iteration=evaluation.iteration,
        evaluation_id=evaluation.evaluation_id,
    )


def build_sort_key(
    record: CandidateComparisonRecord,
    policy: SelectionPolicy,
) -> tuple:
    """Lexicographic key among eligible candidates.

    Order:
    1. Lower objective target error (when prefer_lower_objective_error)
    2. Lower workload fit error
    3. Higher plausibility margin
    4. Higher electrical score
    5. Fewer warnings
    6. Lower utilization / ramp / runtime
    7. Optional judge
    8. candidate_id
    """
    parts: list[object] = []

    if policy.prefer_lower_objective_error:
        err = record.target_error_percent
        parts.append(
            _tie_bucket(err if err is not None else float("inf"), policy)
        )

    if policy.prefer_lower_workload_fit_error:
        fit = record.workload_fit_error
        parts.append(
            _tie_bucket(fit if fit is not None else float("inf"), policy)
        )

    if policy.prefer_higher_plausibility_margin:
        margin = record.plausibility_margin
        parts.append(
            _tie_bucket(-(margin if margin is not None else float("-inf")), policy)
        )

    if policy.prefer_lower_measured_distance:
        dist = record.measured_best_distance
        parts.append(
            _tie_bucket(dist if dist is not None else float("inf"), policy)
        )

    if policy.use_electrical_score:
        score = record.electrical_score
        parts.append(_tie_bucket(-(score if score is not None else float("-inf")), policy))

    if policy.prefer_lower_warning_count:
        parts.append(record.warning_count)

    if policy.prefer_lower_peak_capacity_utilization:
        util = record.capacity_utilization_percent
        parts.append(
            _tie_bucket(util if util is not None else float("inf"), policy)
        )

    if policy.prefer_lower_peak_ramp:
        ramp = record.peak_ramp_mw_per_min
        parts.append(
            _tie_bucket(ramp if ramp is not None else float("inf"), policy)
        )

    runtime = record.runtime_seconds
    parts.append(
        _tie_bucket(runtime if runtime is not None else float("inf"), policy)
    )

    if policy.use_judge_as_tiebreaker:
        parts.append(_JUDGE_ORDINAL.get(str(record.judge_verdict or ""), 99))

    parts.append(record.candidate_id)
    return tuple(parts)


def select_best(
    records: list[CandidateComparisonRecord],
    policy: SelectionPolicy,
) -> CandidateComparisonRecord | None:
    """Return the best eligible record, or None if none are eligible."""
    eligible = [r for r in records if r.eligible]
    if not eligible:
        return None
    return min(eligible, key=lambda r: build_sort_key(r, policy))


def explain_selection(
    winner: CandidateComparisonRecord,
    competitors: list[CandidateComparisonRecord],
    policy: SelectionPolicy,
) -> str:
    """Deterministic human-readable reason. No LLM."""
    eligible = [r for r in competitors if r.eligible]
    others = [r for r in eligible if r.candidate_id != winner.candidate_id]
    clauses = [
        f"{winner.candidate_id} was selected because it passed all required hard gates"
    ]
    if policy.use_electrical_score and winner.electrical_score is not None:
        if not others or all(
            o.electrical_score is None
            or _strictly_better_score(winner.electrical_score, o.electrical_score, policy)
            for o in others
        ):
            if others:
                clauses.append(
                    "achieved the highest deterministic electrical score among "
                    "eligible candidates"
                )
            else:
                clauses.append(
                    f"was the only eligible candidate "
                    f"(electrical score={winner.electrical_score})"
                )
        else:
            clauses.append(
                f"tied on electrical score ({winner.electrical_score}) with "
                "other eligible candidates"
            )
    if winner.blocking_violation_count == 0:
        clauses.append("had zero blocking violations")
    if policy.prefer_lower_warning_count and others:
        if all(winner.warning_count < o.warning_count for o in others):
            clauses.append("had fewer warnings than the remaining tied candidates")
        elif any(
            abs(winner.warning_count - o.warning_count) == 0
            and _scores_tied(winner, o, policy)
            for o in others
        ):
            # Mention stable ID when we fell through to candidate_id.
            if _decided_by_candidate_id(winner, others, policy):
                clauses.append(
                    "won the final stable candidate_id tie-break among otherwise "
                    "equivalent eligible candidates"
                )
    elif _decided_by_candidate_id(winner, others, policy):
        clauses.append(
            "won the final stable candidate_id tie-break among otherwise "
            "equivalent eligible candidates"
        )
    if len(eligible) == 1 and len(clauses) == 2:
        # Only eligible + zero blocking already covered.
        pass
    return "; ".join(clauses) + "."


def pick_diagnostic_candidate(
    records: list[CandidateComparisonRecord],
    eligibility: list[CandidateEligibility],
) -> str | None:
    """Closest-to-success invalid candidate. Never called selected."""
    by_id = {e.candidate_id: e for e in eligibility}
    ineligible = [r for r in records if not r.eligible]
    if not ineligible:
        return None

    def severity(record: CandidateComparisonRecord) -> tuple:
        elig = by_id[record.candidate_id]
        # Lower is better diagnostic (closer to success).
        exec_fail = 0 if elig.execution_passed else 1
        tests_fail = 0 if elig.tests_passed else 1
        electrical_fail = 0 if elig.electrical_validation_passed else 1
        score = record.electrical_score
        # Prefer higher score among equally severe failures.
        score_key = -(score if score is not None else float("-inf"))
        return (exec_fail, tests_fail, electrical_fail, score_key, record.candidate_id)

    return min(ineligible, key=severity).candidate_id


def _tie_bucket(value: float, policy: SelectionPolicy) -> float:
    """Quantize floats so values within tie_tolerance compare equal."""
    tol = policy.tie_tolerance
    if tol <= 0:
        return value
    if value == float("inf") or value == float("-inf"):
        return value
    return round(value / tol) * tol


def _strictly_better_score(a: float, b: float, policy: SelectionPolicy) -> bool:
    return _tie_bucket(a, policy) > _tie_bucket(b, policy)


def _scores_tied(
    a: CandidateComparisonRecord,
    b: CandidateComparisonRecord,
    policy: SelectionPolicy,
) -> bool:
    if not policy.use_electrical_score:
        return True
    if a.electrical_score is None or b.electrical_score is None:
        return a.electrical_score is None and b.electrical_score is None
    return _tie_bucket(a.electrical_score, policy) == _tie_bucket(
        b.electrical_score, policy
    )


def _decided_by_candidate_id(
    winner: CandidateComparisonRecord,
    others: list[CandidateComparisonRecord],
    policy: SelectionPolicy,
) -> bool:
    if not others:
        return False
    for other in others:
        # Same key except candidate_id → ID decided it.
        w_key = build_sort_key(winner, policy)[:-1]
        o_key = build_sort_key(other, policy)[:-1]
        if w_key == o_key:
            return True
    return False
