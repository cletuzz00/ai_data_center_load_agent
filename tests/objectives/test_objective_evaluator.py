"""ObjectiveEvaluator unit tests."""

from __future__ import annotations

import pandas as pd
import pytest

from engine.objectives.evaluator import ObjectiveEvaluator
from engine.objectives.models import ObjectiveSpec
from agents.requirements.schema import DataCenterSpec


def test_target_error_calculation() -> None:
    spec = DataCenterSpec(site_capacity_mw=100.0, pue=1.2)
    objective = ObjectiveSpec(target_total_power_mw=90.0)
    frame = pd.DataFrame(
        {
            "time_seconds": [0.0, 60.0],
            "total_power_mw": [91.2, 90.0],
            "it_power_mw": [76.0, 75.0],
            "cooling_power_mw": [12.92, 12.75],
            "auxiliary_power_mw": [2.28, 2.25],
        }
    )
    result = ObjectiveEvaluator().evaluate(
        run_id="r1",
        candidate_id="c1",
        spec=spec,
        objective=objective,
        electrical=None,
        frame=frame,
    )
    assert result.status == "evaluated"
    assert result.observed_peak_total_power_mw == pytest.approx(91.2)
    assert result.target_error_mw == pytest.approx(1.2)
    assert result.target_error_percent == pytest.approx(1.2 / 90.0 * 100.0)


def test_not_applicable_without_targets() -> None:
    result = ObjectiveEvaluator().evaluate(
        run_id="r1",
        candidate_id="c1",
        spec=DataCenterSpec(),
        objective=ObjectiveSpec(),
        electrical=None,
        frame=pd.DataFrame({"time_seconds": [0.0], "total_power_mw": [1.0]}),
    )
    assert result.status == "not_applicable"
