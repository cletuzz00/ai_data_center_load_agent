"""EndToEndRunner tests. Injected mocks only. No live model / network."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents.analyzer.providers.mock import MockAnalyzerLLM
from agents.designer.providers.mock import MockDesignerLLM
from agents.judge.providers.mock import MockJudgeLLM
from engine.objectives.models import ObjectiveSpec
from agents.pcoder.providers.mock import MockPCoderLLM
from pipeline.end_to_end import EndToEndRunner
from pipeline.orchestrator import Pipeline
from agents.programmer.providers.mock import MockProgrammerLLM
from agents.requirements.llm import MockRequirementsLLM
from agents.requirements.schema import RequirementsExtraction
from agents.summarizer.providers.mock import MockSummarizerLLM


READY_FIELDS = {
    "site_capacity_mw": 100,
    "number_of_nodes": 10_000,
    "gpus_per_node": 8,
    "gpu_idle_w": 100,
    "gpu_max_w": 700,
    "cpu_power_w": 300,
    "memory_power_w": 150,
    "other_node_power_w": 100,
    "psu_efficiency": 0.95,
    "pue": 1.2,
    "power_factor": 0.95,
    "cooling_fraction_of_overhead": 0.85,
    "workload_type": "training",
    "duration_hours": 1,
    "timestep_seconds": 60,
    "random_seed": 42,
}


def _ready_requirements_llm() -> MockRequirementsLLM:
    return MockRequirementsLLM(
        canned=[RequirementsExtraction(extracted_fields=dict(READY_FIELDS))]
    )


def _runner(tmp_path: Path, *, requirements_llm=None, **kwargs) -> EndToEndRunner:
    return EndToEndRunner(
        runs_dir=str(tmp_path),
        run_id=kwargs.pop("run_id", "e2e-test"),
        requirements_llm=requirements_llm or _ready_requirements_llm(),
        programmer_llm=kwargs.pop("programmer_llm", MockProgrammerLLM()),
        designer_llm=kwargs.pop("designer_llm", MockDesignerLLM()),
        judge_llm=kwargs.pop("judge_llm", MockJudgeLLM()),
        analyzer_llm=kwargs.pop("analyzer_llm", MockAnalyzerLLM()),
        pcoder_llm=kwargs.pop("pcoder_llm", MockPCoderLLM()),
        summarizer_llm=kwargs.pop("summarizer_llm", MockSummarizerLLM()),
        **kwargs,
    )


def test_clarification_does_not_call_programmer(tmp_path: Path) -> None:
    programmer = MockProgrammerLLM()
    runner = _runner(
        tmp_path,
        run_id="e2e-clarify",
        requirements_llm=MockRequirementsLLM(),
        programmer_llm=programmer,
    )
    result = runner.run(["Generate an electrical load profile for a 100 MW AI data center."])
    assert result.status == "needs_clarification"
    assert result.questions
    assert result.finalization_result is None
    assert not (tmp_path / runner.run_id / "final").exists()
    assert programmer.calls == 0


def test_infeasible_blocks_programmer(tmp_path: Path) -> None:
    programmer = MockProgrammerLLM()
    runner = _runner(tmp_path, run_id="e2e-infeas", programmer_llm=programmer)
    objective = ObjectiveSpec(
        target_total_power_mw=500.0,
        field_sources={"target_total_power_mw": "user_confirmed"},
    )
    result = runner.run(
        ["Use the complete baseline specification."],
        objective=objective,
    )
    assert result.status == "infeasible"
    assert result.error_reason is not None
    assert result.programmer_result is None
    assert result.finalization_result is None
    assert programmer.calls == 0
    assert not (tmp_path / runner.run_id / "final").exists()


def test_happy_path_writes_final_package(tmp_path: Path) -> None:
    runner = _runner(tmp_path, run_id="e2e-happy")
    objective = ObjectiveSpec(
        target_total_power_mw=50.0,
        field_sources={"target_total_power_mw": "user_confirmed"},
    )
    result = runner.run(
        ["Use the complete baseline specification."],
        objective=objective,
        max_iterations=1,
    )
    assert result.status in {"success", "selected", "no_eligible_candidate"}
    assert result.optimization_result is not None
    assert result.selection_result is not None
    assert result.summary_result is not None
    assert result.finalization_result is not None
    final_dir = Path(result.finalization_result.final_directory)
    assert final_dir.exists()
    assert (final_dir / "manifest.json").exists()
    if result.status == "success":
        assert (final_dir / "load_profile.csv").exists()


def test_blind_cori_regression_packages_varying_unit_correct_profile(tmp_path: Path) -> None:
    """Same physical scenario and feasible target, no schedules or measured feedback."""
    from notebooks.eval_explorer import LAST_TARGETS

    brief = next(t.message for t in LAST_TARGETS if t.name == "cori")
    # Express the same physical brief in mixed units; no dataset is loaded.
    brief = brief.replace("5.7 MW", "5700 kW").replace("215 W", "0.215 kW")
    runner = _runner(
        tmp_path, run_id="cori-blind-regression",
        requirements_llm=MockRequirementsLLM(),
        enable_measured_library=False,
    )
    runner.retry_config = runner.retry_config.model_copy(update={"max_pipeline_restarts": 1})
    result = runner.run(
        [brief],
        objective=ObjectiveSpec(target_total_power_mw=4.0),
        max_iterations=1,
    )
    assert result.status == "success", result.error_reason
    assert result.finalization_result is not None
    directory = Path(result.finalization_result.final_directory)
    spec = json.loads((directory / "specification.json").read_text())
    assert spec["max_ramp_mw_per_min"] is None and spec["workload_model"] is None
    assert spec["site_capacity_mw"] == 5.7 and spec["gpu_max_w"] == 215
    assert not (directory / "measured_library.json").exists()
    profile = pd.read_csv(directory / "load_profile.csv")
    assert list(profile) == [
        "time_seconds", "total_power_mw", "it_power_mw", "cooling_power_mw", "auxiliary_power_mw"
    ]
    assert len(profile) == 2880 and profile["total_power_mw"].nunique() > 1
    detailed = pd.read_csv(directory / "load_profile_detailed.csv")
    np.testing.assert_allclose(profile["it_power_mw"], 9688 * detailed["node_power_w"] / 1e6)
    np.testing.assert_allclose(profile["total_power_mw"], 1.2 * profile["it_power_mw"])
    report = json.loads((directory / "validation_report.json").read_text())
    assert report["passed"] and report["metrics"]["p95_abs_ramp_mw_per_min"] > 0


def test_measured_mode_enables_validator_not_prior(tmp_path: Path) -> None:
    import pandas as pd

    csv_path = tmp_path / "frontier.csv"
    rows = []
    for month, total in ((1, 11.0), (2, 12.0), (10, 20.0), (11, 21.0)):
        rows.append(
            {
                "Date/Time": f"2023-{month:02d}-01 0:00",
                "Overall_WasteHeat": 1.0,
                "Frontier Compute Power": total - 1.0,
                "Frontier Facility accessory Power": 0.5,
                "Frontier Total Power": total,
                "Power Usage Effectiveness?": 1.05,
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        "\n".join(
            [
                "dataset_id: e2e_frontier",
                f"source_csv: {csv_path}",
                "format: frontier_v1",
                "timestep_seconds: 600",
                "split:",
                "  strategy: chronological",
                '  train_end_exclusive: "2023-10-01T00:00:00"',
                "feature_version: measured_features_v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    programmer = MockProgrammerLLM()
    runner = _runner(
        tmp_path,
        run_id="e2e-measured",
        programmer_llm=programmer,
        measured_dataset=csv_path,
        measured_manifest=manifest_path,
    )
    assert runner.measured_validator is not None
    assert runner.measured_validator.manifest.dataset_id == "e2e_frontier"
    result = runner.run(
        ["Use the complete baseline specification."],
        max_iterations=1,
    )
    assert programmer.calls >= 1
    assert "### MEASURED WORKLOAD PRIOR (statistics only)" not in programmer.prompts[0]
    history = (tmp_path / runner.run_id / "requirements_history.jsonl").read_text(
        encoding="utf-8"
    )
    assert "MEASURED_VALIDATION_LOADED" in history
    assert "MEASURED_PRIOR_LOADED" not in history
    assert result.programmer_result is not None
    assert result.programmer_result.generation_metadata.get("measured_prior") is not True


def test_oneshot_pipeline_has_no_finalization(tmp_path: Path) -> None:
    pipeline = Pipeline(
        runs_dir=str(tmp_path),
        run_id="e2e-oneshot",
        requirements_llm=_ready_requirements_llm(),
        programmer_llm=MockProgrammerLLM(),
        designer_llm=MockDesignerLLM(),
        judge_llm=MockJudgeLLM(),
        analyzer_llm=MockAnalyzerLLM(),
        pcoder_llm=MockPCoderLLM(),
    )
    result = pipeline.run(["Use the complete baseline specification."])
    assert result.status in {
        "success",
        "program_failed",
        "tests_failed",
        "timeout",
        "executor_error",
        "generation_failed",
        "design_failed",
    }
    assert not hasattr(result, "finalization_result") or not getattr(
        result, "finalization_result", None
    )
    assert not (tmp_path / "e2e-oneshot" / "final").exists()
