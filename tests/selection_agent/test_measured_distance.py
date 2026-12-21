"""Selection prefers lower measured peer distance when enabled."""

from __future__ import annotations

from engine.selection.comparison import build_comparison_record, select_best
from engine.selection.eligibility import evaluate_eligibility
from engine.measured.models import MeasuredValidationResult
from tests.selection_agent.helpers import (
    make_optimization_result,
    make_spec,
    policy,
    valid_eval,
)


def test_lower_measured_distance_wins() -> None:
    spec = make_spec()
    near = valid_eval(spec, "candidate_001", 1, score=100.0, warnings=0)
    far = valid_eval(spec, "baseline", 0, score=100.0, warnings=0)
    near.measured_validation = MeasuredValidationResult(
        passed=True,
        blocking=False,
        soft_guide=True,
        measured_best_distance=0.2,
        best_peer_id="m100_2022",
    )
    far.measured_validation = MeasuredValidationResult(
        passed=True,
        blocking=False,
        soft_guide=True,
        measured_best_distance=1.8,
        best_peer_id="m100_2022",
    )
    evaluations = [far, near]
    pol = policy(
        prefer_lower_measured_distance=True,
        prefer_lower_workload_fit_error=False,
        prefer_higher_plausibility_margin=False,
    )
    result = make_optimization_result(spec, evaluations)
    eligibility = [evaluate_eligibility(e, result, pol) for e in evaluations]
    records = [
        build_comparison_record(e, elig)
        for e, elig in zip(evaluations, eligibility, strict=True)
    ]
    winner = select_best(records, pol)
    assert winner is not None
    assert winner.candidate_id == "candidate_001"
