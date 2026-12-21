"""A site's capacity is not a measured or contracted ramp limit."""

from __future__ import annotations

from agents.requirements.facility_defaults import load_facility_defaults
from agents.requirements.schema import DataCenterSpec


def test_facility_defaults_do_not_propose_a_ramp_limit() -> None:
    assert "max_ramp_fraction_of_site_capacity_per_min" not in load_facility_defaults()


def test_saved_ramp_remains_loadable_without_reinterpreting_provenance() -> None:
    assert DataCenterSpec.model_validate({"site_capacity_mw": 5.7}).max_ramp_mw_per_min is None
    old_spec = {"site_capacity_mw": 5.7, "max_ramp_mw_per_min": 0.114}
    assert DataCenterSpec.model_validate(old_spec).max_ramp_mw_per_min == 0.114
