"""Deterministic readiness-gate tests."""

from __future__ import annotations

from agents.requirements.schema import DataCenterSpec, RequirementsState
from agents.requirements.storage import utc_now
from agents.requirements.validator import evaluate_readiness


def _state(**spec_fields: object) -> RequirementsState:
    now = utc_now()
    return RequirementsState(
        run_id="test",
        spec=DataCenterSpec.model_validate(spec_fields),
        created_at=now,
        updated_at=now,
    )


def test_incomplete_spec_is_not_ready() -> None:
    result = evaluate_readiness(_state(site_capacity_mw=100))
    assert result.ready is False
    assert "number_of_servers" in result.missing_fields
    assert result.clarification_questions


def test_invalid_pue_is_not_ready() -> None:
    result = evaluate_readiness(_state(pue=0.8))
    assert result.ready is False
    assert "pue" in result.invalid_fields or "pue" in result.conflicting_fields


def test_invalid_power_factor_fails() -> None:
    result = evaluate_readiness(_state(power_factor=1.2))
    assert result.ready is False
    assert "power_factor" in result.invalid_fields


def test_idle_above_max_is_a_conflict() -> None:
    result = evaluate_readiness(_state(gpu_idle_w=800, gpu_max_w=700))
    assert result.ready is False
    assert "gpu_idle_w" in result.conflicting_fields
    assert "gpu_max_w" in result.conflicting_fields


def test_complete_valid_spec_is_ready() -> None:
    result = evaluate_readiness(
        _state(
            site_capacity_mw=100,
            number_of_servers=10_000,
            gpus_per_server=8,
            gpu_idle_w=100,
            gpu_max_w=700,
            psu_efficiency=0.94,
            pue=1.3,
            power_factor=0.95,
            workload_type="training",
            duration_hours=1,
            timestep_seconds=1,
        )
    )
    assert result.ready is True
    assert result.missing_fields == []
    assert result.invalid_fields == []
    assert result.conflicting_fields == []
    assert result.clarification_questions == []


def test_questions_reference_known_values() -> None:
    result = evaluate_readiness(
        _state(site_capacity_mw=100, number_of_servers=10_000, gpus_per_server=8)
    )
    joined = " ".join(result.clarification_questions)
    assert "100" in joined
    assert "10,000" in joined or "10000" in joined
