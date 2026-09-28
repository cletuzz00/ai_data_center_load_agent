"""Objective + feasibility + simple primary output integration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.finalization.finalizer import Finalizer
from engine.objectives.models import ObjectiveSpec
from engine.selection.selector import CandidateSelector
from agents.summarizer.agent import SummarizerAgent
from agents.summarizer.providers.mock import MockSummarizerLLM
from tests.summarizer_agent.helpers import (
    make_optimization_result,
    make_spec,
    materialize_evaluation,
)
from tests.selection_agent.helpers import capacity_violation


def test_e2e_simple_primary_package(tmp_path: Path) -> None:
    spec = make_spec(pue=1.2, cooling_fraction_of_overhead=0.85, site_capacity_mw=100.0)
    run_id = "obj-e2e"
    # Write a reconciled primary profile for the winning candidate.
    profile = tmp_path / run_id / "profiles" / "candidate_002_load_profile.csv"
    profile.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "time_seconds": [0.0, 60.0],
            "total_power_mw": [90.0, 90.0],
            "it_power_mw": [75.0, 75.0],
            "cooling_power_mw": [12.75, 12.75],
            "auxiliary_power_mw": [2.25, 2.25],
            "gpu_utilization": [0.5, 0.5],
            "gpu_power_w": [400.0, 400.0],
            "server_power_w": [1000.0, 1000.0],
            "apparent_power_mva": [94.7368, 94.7368],
            "reactive_power_mvar": [30.0, 30.0],
        }
    ).to_csv(profile, index=False)

    baseline = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="baseline",
        iteration=0,
        run_id=run_id,
        electrical_passed=False,
        score=72.0,
        peak_facility_power_mw=120.0,
        violations=[capacity_violation()],
    )
    c2 = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="candidate_002",
        iteration=2,
        source="# winner\nX=100\n",
        run_id=run_id,
        electrical_passed=True,
        score=100.0,
        peak_facility_power_mw=90.0,
    )
    c2.execution_result.load_profile_path = str(profile)  # type: ignore[union-attr]
    c2.objective.target_error_percent = 0.0
    c2.objective.target_total_power_mw = 90.0

    opt = make_optimization_result(spec, [baseline, c2], run_id=run_id)
    selection = CandidateSelector(runs_dir=str(tmp_path), persist=True).select(opt, spec)
    assert selection.status == "selected"
    assert selection.selected_candidate_id == "candidate_002"

    summary = SummarizerAgent(
        llm=MockSummarizerLLM(),
        runs_dir=str(tmp_path),
        provider="mock",
        model_name="mock",
    ).summarize(spec, opt, selection)
    objective = ObjectiveSpec(target_total_power_mw=90.0)
    result = Finalizer(runs_dir=tmp_path).finalize(
        spec, opt, selection, summary, objective=objective
    )
    assert result.status in {"completed", "completed_with_warnings"}
    final = Path(result.final_directory)
    primary = pd.read_csv(final / "load_profile.csv")
    assert list(primary.columns) == [
        "time_seconds",
        "total_power_mw",
        "it_power_mw",
        "cooling_power_mw",
        "auxiliary_power_mw",
    ]
    assert float(primary["total_power_mw"].iloc[0]) == pytest.approx(90.0)
    assert float(primary["cooling_power_mw"].iloc[0]) == pytest.approx(12.75)
    assert (final / "objective.json").is_file()
    metrics = (final / "metrics.json").read_text(encoding="utf-8")
    assert "peak_total_power_mw" in metrics
    assert "DATA CENTER POWER SUMMARY" in (final / "final_summary.md").read_text(
        encoding="utf-8"
    )
