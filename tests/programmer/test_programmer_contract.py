"""Code-generation contract constants."""

from __future__ import annotations

from programmer.contracts import REQUIRED_COLUMNS, REQUIRED_ENTRYPOINT, TRUSTED_APIS


def test_required_entrypoint_and_columns() -> None:
    assert REQUIRED_ENTRYPOINT == "generate_load_profile"
    assert "facility_power_mw" in REQUIRED_COLUMNS
    assert "reactive_power_mvar" in REQUIRED_COLUMNS
    assert "electrical.gpu.gpu_power_w" in TRUSTED_APIS
