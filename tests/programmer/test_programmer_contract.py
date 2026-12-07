"""Code-generation contract constants."""

from __future__ import annotations

from agents.programmer.contracts import (
    DETAILED_COLUMNS,
    PRIMARY_COLUMNS,
    REQUIRED_COLUMNS,
    REQUIRED_ENTRYPOINT,
    TRUSTED_APIS,
)


def test_required_entrypoint_and_columns() -> None:
    assert REQUIRED_ENTRYPOINT == "generate_load_profile"
    assert REQUIRED_COLUMNS[:5] == PRIMARY_COLUMNS
    assert "gpu_utilization" in REQUIRED_COLUMNS
    assert "gpu_power_w" in REQUIRED_COLUMNS
    assert "node_power_w" in REQUIRED_COLUMNS
    assert "total_power_mw" in REQUIRED_COLUMNS
    assert "cooling_power_mw" in REQUIRED_COLUMNS
    assert "reactive_power_mvar" in DETAILED_COLUMNS
    assert "engine.electrical.agent_profile.build_agent_profile" in TRUSTED_APIS
    assert "engine.electrical.facility.overhead_breakdown_w" in TRUSTED_APIS
    assert "engine.electrical.workload.generate_ar1_utilization" in TRUSTED_APIS
