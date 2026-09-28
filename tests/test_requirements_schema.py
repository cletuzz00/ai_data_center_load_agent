"""Schema and readiness-policy tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.requirements.policy import QUESTION_PRIORITY, REQUIRED_FOR_BASELINE
from agents.requirements.schema import DataCenterSpec, RequirementsExtraction


def test_spec_fields_are_optional() -> None:
    spec = DataCenterSpec()
    assert spec.site_capacity_mw is None
    assert spec.pue is None


def test_spec_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        DataCenterSpec.model_validate({"not_a_field": 1})


def test_spec_accepts_partial_typed_values() -> None:
    spec = DataCenterSpec(site_capacity_mw=100, number_of_servers=10_000)
    assert spec.site_capacity_mw == 100
    assert spec.gpus_per_server is None


def test_baseline_policy_is_centralized() -> None:
    expected = {
        "site_capacity_mw",
        "number_of_servers",
        "gpus_per_server",
        "gpu_idle_w",
        "gpu_max_w",
        "psu_efficiency",
        "pue",
        "power_factor",
        "workload_type",
        "duration_hours",
        "timestep_seconds",
    }
    assert REQUIRED_FOR_BASELINE == expected
    assert set(REQUIRED_FOR_BASELINE).issubset(set(QUESTION_PRIORITY) | {"psu_efficiency"})
    assert "psu_efficiency" in REQUIRED_FOR_BASELINE


def test_extraction_ignores_ready_flag_at_model_level() -> None:
    extraction = RequirementsExtraction.model_validate(
        {"extracted_fields": {"pue": 1.2}, "ready": True}
    )
    assert extraction.extracted_fields["pue"] == 1.2
    assert not hasattr(extraction, "ready") or not getattr(extraction, "ready", False)
