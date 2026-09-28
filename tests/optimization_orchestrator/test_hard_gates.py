"""Hard gates are deterministic: execution + tests + electrical validation only."""

from __future__ import annotations

import pytest

from engine.optimization.hard_gates import (
    build_objective_snapshot,
    evaluation_status,
    hard_gate_passed,
)
from tests.judge_agent.helpers import make_electrical, make_execution
from tests.optimization_orchestrator.helpers import make_spec


def test_all_three_gates_required() -> None:
    spec = make_spec()
    execution = make_execution(spec, status="success")
    electrical = make_electrical(spec, passed=True)
    assert hard_gate_passed(execution, electrical) is True


@pytest.mark.parametrize(
    ("status", "load_profile_path", "electrical_passed"),
    [
        ("success", "/tmp/load_profile.csv", False),
        ("tests_failed", "/tmp/load_profile.csv", True),
        ("program_failed", None, True),
        ("timeout", None, True),
        ("executor_error", None, False),
    ],
)
def test_any_failing_gate_blocks(
    status: str,
    load_profile_path: str | None,
    electrical_passed: bool,
) -> None:
    spec = make_spec()
    execution = make_execution(spec, status=status, load_profile_path=load_profile_path)
    electrical = make_electrical(spec, passed=electrical_passed)
    assert hard_gate_passed(execution, electrical) is False


def test_missing_components_never_pass() -> None:
    spec = make_spec()
    assert hard_gate_passed(None, make_electrical(spec)) is False
    assert hard_gate_passed(make_execution(spec), None) is False


def test_evaluation_status_execution_failure() -> None:
    spec = make_spec()
    execution = make_execution(spec, status="program_failed", load_profile_path=None)
    electrical = make_electrical(spec, passed=False)
    status = evaluation_status(
        execution,
        electrical,
        None,
        None,
        judge_requested=False,
    )
    assert status == "execution_failed"


def test_evaluation_status_completed_when_electrical_fails() -> None:
    spec = make_spec()
    execution = make_execution(spec, status="success")
    electrical = make_electrical(spec, passed=False, score=72.0)
    analysis_stub = _completed_analysis(spec, execution, electrical)
    status = evaluation_status(
        execution,
        electrical,
        None,
        analysis_stub,
        judge_requested=False,
    )
    # Failing electrical validation is a measurement, not an evaluation breakdown.
    assert status == "completed"


def test_objective_snapshot_separates_deterministic_and_llm_data() -> None:
    spec = make_spec()
    execution = make_execution(spec, status="success")
    electrical = make_electrical(spec, passed=False, score=72.0)
    snapshot = build_objective_snapshot(execution, electrical, None, None)
    assert snapshot.electrical_score == 72.0
    assert snapshot.electrical_validation_passed is False
    assert snapshot.peak_facility_power_mw == 120.0
    assert snapshot.site_capacity_mw == float(spec.site_capacity_mw or 0)
    assert snapshot.capacity_exceedance_mw == pytest.approx(20.0)
    assert snapshot.judge_verdict is None
    assert snapshot.analyzer_next_action is None


def test_objective_snapshot_clamps_exceedance_at_zero() -> None:
    spec = make_spec()
    execution = make_execution(spec, status="success")
    electrical = make_electrical(spec, passed=True)
    snapshot = build_objective_snapshot(execution, electrical, None, None)
    assert snapshot.capacity_exceedance_mw == 0.0


def _completed_analysis(spec, execution, electrical):
    from tests.pcoder_agent.helpers import make_analysis

    analysis = make_analysis(spec, run_id=execution.run_id)
    return analysis.model_copy(
        update={
            "execution_id": execution.execution_id,
            "validation_id": electrical.validation_id,
        }
    )
