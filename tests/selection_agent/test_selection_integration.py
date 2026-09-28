"""Integration cases for CandidateSelector (offline, deterministic)."""

from __future__ import annotations

from pathlib import Path

from engine.optimization.models import BASELINE_CANDIDATE_ID
from engine.selection.reporting import format_comparison_table
from engine.selection.selector import CandidateSelector
from tests.selection_agent.helpers import (
    invalid_electrical_eval,
    make_optimization_result,
    make_spec,
    policy,
    valid_eval,
)


def test_integration_case_stronger_valid_candidate(tmp_path: Path) -> None:
    """§32 — baseline pass/94, candidate_001 fail/99, candidate_002 pass/100."""
    spec = make_spec()
    evaluations = [
        valid_eval(spec, BASELINE_CANDIDATE_ID, 0, score=94.0, warnings=1, utilization=97.0, ramp=4.1),
        invalid_electrical_eval(spec, "candidate_001", 1, score=99.0),
        valid_eval(spec, "candidate_002", 2, score=100.0, warnings=0, utilization=96.0, ramp=2.8),
    ]
    opt = make_optimization_result(spec, evaluations)
    result = CandidateSelector(runs_dir=str(tmp_path)).select(
        opt, spec=spec, policy=policy()
    )

    eligible_ids = {e.candidate_id for e in result.eligibility_results if e.eligible}
    excluded_ids = {e.candidate_id for e in result.eligibility_results if not e.eligible}
    assert eligible_ids == {BASELINE_CANDIDATE_ID, "candidate_002"}
    assert excluded_ids == {"candidate_001"}
    assert result.status == "selected"
    assert result.selected_candidate_id == "candidate_002"
    assert "hard gates" in result.selection_reason.lower()
    assert "electrical score" in result.selection_reason.lower()

    table = format_comparison_table(result.eligibility_results, result.comparison_records)
    assert "candidate_001" in table
    assert "candidate_002" in table
    assert "Yes" in table
    assert "No" in table


def test_integration_baseline_selected_when_strongest(tmp_path: Path) -> None:
    """§33 — baseline 100, candidate_001 95, candidate_002 fail → baseline."""
    spec = make_spec()
    evaluations = [
        valid_eval(spec, BASELINE_CANDIDATE_ID, 0, score=100.0),
        valid_eval(spec, "candidate_001", 1, score=95.0),
        invalid_electrical_eval(spec, "candidate_002", 2),
    ]
    result = CandidateSelector(runs_dir=str(tmp_path)).select(
        make_optimization_result(spec, evaluations),
        spec=spec,
        policy=policy(),
    )
    assert result.status == "selected"
    assert result.selected_candidate_id == BASELINE_CANDIDATE_ID
    assert result.selected_candidate is not None
    assert result.selected_candidate.candidate_id == BASELINE_CANDIDATE_ID


def test_integration_all_invalid_exposes_diagnostic(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        invalid_electrical_eval(spec, BASELINE_CANDIDATE_ID, 0, score=70.0),
        invalid_electrical_eval(spec, "candidate_001", 1, score=99.0),
    ]
    result = CandidateSelector(runs_dir=str(tmp_path)).select(
        make_optimization_result(spec, evaluations),
        spec=spec,
        policy=policy(),
    )
    assert result.status == "no_eligible_candidate"
    assert result.selected_candidate_id is None
    assert result.best_diagnostic_candidate_id == "candidate_001"
    assert len(result.eligibility_results) == 2
    assert len(result.comparison_records) == 2


def test_integration_tied_candidates_stable_break(tmp_path: Path) -> None:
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
    first = CandidateSelector(runs_dir=str(tmp_path)).select(
        make_optimization_result(spec, evaluations),
        spec=spec,
        policy=policy(),
    )
    second = CandidateSelector(runs_dir=str(tmp_path)).select(
        make_optimization_result(spec, evaluations),
        spec=spec,
        policy=policy(),
    )
    assert first.selected_candidate_id == second.selected_candidate_id == "candidate_001"
    assert first.policy_version == "selection_v1"
    assert first.policy_hash == second.policy_hash
