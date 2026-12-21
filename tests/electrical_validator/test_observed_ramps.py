"""Ramp observations are independent of whether the user imposed a limit."""

import pandas as pd
import pytest

from agents.requirements.schema import DataCenterSpec
from engine.validation.checks.ramp_rate import validate_ramp_rate
from engine.validation.config import ValidationToleranceConfig


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1000.0])
def test_observe_then_enforce(scale: float) -> None:
    # Includes a falling edge and unequal intervals: 2 and 3 units per minute.
    frame = pd.DataFrame({
        "time_seconds": [0, 30, 150],
        "total_power_mw": [10 * scale, 11 * scale, 5 * scale],
    })
    config = ValidationToleranceConfig()
    observed = validate_ramp_rate(frame, DataCenterSpec(), config)
    assert observed.skipped and observed.passed
    assert observed.metrics["peak_ramp_mw_per_min"] == pytest.approx(3 * scale)
    assert observed.metrics["average_absolute_ramp_mw_per_min"] == pytest.approx(2.5 * scale)
    assert observed.metrics["p95_abs_ramp_mw_per_min"] == pytest.approx(2.95 * scale)
    limited = validate_ramp_rate(frame, DataCenterSpec(max_ramp_mw_per_min=2.5 * scale), config)
    assert not limited.passed
    assert limited.violations[0].timestamp == 150
    assert limited.violations[0].observed_value == pytest.approx(3 * scale)


def test_one_sample_has_no_ramp_statistic() -> None:
    frame = pd.DataFrame({"time_seconds": [0], "total_power_mw": [1.0]})
    result = validate_ramp_rate(frame, DataCenterSpec(), ValidationToleranceConfig())
    assert result.passed
    assert all(value is None for value in result.metrics.values())
