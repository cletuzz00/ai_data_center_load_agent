"""Lexicographic comparison, ties, and float tolerance."""

from __future__ import annotations

from engine.selection.comparison import (
    build_comparison_record,
    build_sort_key,
    pick_diagnostic_candidate,
    select_best,
)
from engine.selection.eligibility import evaluate_eligibility
from tests.selection_agent.helpers import (
    make_optimization_result,
    make_spec,
    policy,
    valid_eval,
)


def _records(spec, evaluations, pol=None):
    pol = pol or policy()
    result = make_optimization_result(spec, evaluations)
    eligibility = [evaluate_eligibility(e, result, pol) for e in evaluations]
    records = [
        build_comparison_record(e, elig)
        for e, elig in zip(evaluations, eligibility, strict=True)
    ]
    return records, eligibility


def test_higher_score_wins() -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(spec, "baseline", 0, score=94.0),
        valid_eval(spec, "candidate_002", 2, score=100.0),
    ]
    records, _ = _records(spec, evaluations)
    winner = select_best(records, policy())
    assert winner is not None
    assert winner.candidate_id == "candidate_002"


def test_warnings_break_score_tie() -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(spec, "baseline", 0, score=100.0, warnings=1),
        valid_eval(spec, "candidate_001", 1, score=100.0, warnings=0),
    ]
    records, _ = _records(spec, evaluations)
    winner = select_best(records, policy())
    assert winner is not None
    assert winner.candidate_id == "candidate_001"


def test_utilization_breaks_tie_when_enabled() -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(spec, "baseline", 0, score=100.0, warnings=0, utilization=98.0),
        valid_eval(spec, "candidate_001", 1, score=100.0, warnings=0, utilization=96.0),
    ]
    pol = policy(
        prefer_lower_peak_capacity_utilization=True,
        prefer_lower_workload_fit_error=False,
        prefer_higher_plausibility_margin=False,
    )
    records, _ = _records(spec, evaluations, pol)
    winner = select_best(records, pol)
    assert winner is not None
    assert winner.candidate_id == "candidate_001"


def test_ramp_breaks_tie_when_enabled() -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(
            spec, "baseline", 0, score=100.0, warnings=0, utilization=96.0, ramp=4.1
        ),
        valid_eval(
            spec, "candidate_002", 2, score=100.0, warnings=0, utilization=96.0, ramp=2.8
        ),
    ]
    pol = policy(
        prefer_lower_peak_ramp=True,
        prefer_lower_peak_capacity_utilization=False,
        prefer_lower_workload_fit_error=False,
        prefer_higher_plausibility_margin=False,
    )
    records, _ = _records(spec, evaluations, pol)
    winner = select_best(records, pol)
    assert winner is not None
    assert winner.candidate_id == "candidate_002"


def test_plausibility_margin_breaks_tie() -> None:
    spec = make_spec()
    low = valid_eval(spec, "baseline", 0, score=100.0, warnings=0)
    high = valid_eval(spec, "candidate_001", 1, score=100.0, warnings=0)
    assert low.electrical_validation is not None
    assert high.electrical_validation is not None
    low.electrical_validation.metrics.plausibility_margin = 0.01
    high.electrical_validation.metrics.plausibility_margin = 0.20
    low.electrical_validation.metrics.workload_fit_error = 0.0
    high.electrical_validation.metrics.workload_fit_error = 0.0
    pol = policy(prefer_higher_plausibility_margin=True)
    records, _ = _records(spec, [low, high], pol)
    winner = select_best(records, pol)
    assert winner is not None
    assert winner.candidate_id == "candidate_001"


def test_stable_candidate_id_tiebreak() -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(
            spec,
            "candidate_002",
            2,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
        ),
        valid_eval(
            spec,
            "candidate_001",
            1,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
        ),
    ]
    records, _ = _records(spec, evaluations)
    winner = select_best(records, policy())
    assert winner is not None
    assert winner.candidate_id == "candidate_001"


def test_float_tolerance_treats_near_scores_as_tie() -> None:
    spec = make_spec()
    pol = policy(tie_tolerance=1e-4)
    evaluations = [
        valid_eval(
            spec,
            "candidate_002",
            2,
            score=100.0000000001,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
        ),
        valid_eval(
            spec,
            "candidate_001",
            1,
            score=99.9999999997,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
        ),
    ]
    records, _ = _records(spec, evaluations, pol)
    key_a = build_sort_key(records[0], pol)[0]
    key_b = build_sort_key(records[1], pol)[0]
    assert key_a == key_b
    winner = select_best(records, pol)
    assert winner is not None
    assert winner.candidate_id == "candidate_001"


def test_energy_does_not_decide_winner() -> None:
    """TEST P — energy is recorded but never used in the sort key."""
    spec = make_spec()
    evaluations = [
        valid_eval(
            spec,
            "candidate_001",
            1,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            energy=10.0,
            runtime=1.0,
        ),
        valid_eval(
            spec,
            "candidate_002",
            2,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            energy=90.0,
            runtime=1.0,
        ),
    ]
    records, _ = _records(spec, evaluations)
    # Same sort key except candidate_id → candidate_001 wins, not lower energy.
    winner = select_best(records, policy())
    assert winner is not None
    assert winner.candidate_id == "candidate_001"
    assert records[0].total_energy_mwh == 10.0
    assert records[1].total_energy_mwh == 90.0


def test_judge_tiebreaker_optional() -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(
            spec,
            "candidate_001",
            1,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
            judge_verdict="needs_improvement",
        ),
        valid_eval(
            spec,
            "candidate_002",
            2,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
            judge_verdict="acceptable",
        ),
    ]
    default_winner = select_best(_records(spec, evaluations)[0], policy())
    assert default_winner is not None
    assert default_winner.candidate_id == "candidate_001"

    judge_pol = policy(use_judge_as_tiebreaker=True)
    judge_winner = select_best(_records(spec, evaluations, judge_pol)[0], judge_pol)
    assert judge_winner is not None
    assert judge_winner.candidate_id == "candidate_002"


def test_diagnostic_prefers_near_success() -> None:
    spec = make_spec()
    from tests.selection_agent.helpers import invalid_electrical_eval, make_evaluation

    evaluations = [
        make_evaluation(
            spec,
            candidate_id="candidate_001",
            iteration=1,
            execution_status="program_failed",
            load_profile_path=None,
            electrical_passed=False,
            score=0.0,
        ),
        invalid_electrical_eval(spec, "candidate_002", 2, score=99.0),
    ]
    records, eligibility = _records(spec, evaluations)
    assert pick_diagnostic_candidate(records, eligibility) == "candidate_002"
