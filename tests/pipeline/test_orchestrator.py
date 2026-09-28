"""Pipeline orchestrator tests. Injected mocks only. No live model."""

from __future__ import annotations

from pathlib import Path

from agents.analyzer.providers.mock import MockAnalyzerLLM
from agents.designer.providers.mock import MockDesignerLLM
from agents.judge.providers.mock import MockJudgeLLM
from agents.pcoder.providers.mock import MockPCoderLLM
from pipeline.orchestrator import Pipeline
from agents.programmer.models import ProgrammerGeneration
from agents.programmer.providers.mock import MockProgrammerLLM, default_generation
from agents.requirements.llm import MockRequirementsLLM
from agents.requirements.schema import RequirementsExtraction


READY_FIELDS = {
    "site_capacity_mw": 100,
    "number_of_servers": 10_000,
    "gpus_per_server": 8,
    "gpu_idle_w": 100,
    "gpu_max_w": 700,
    "cpu_power_w": 300,
    "memory_power_w": 150,
    "other_server_power_w": 100,
    "psu_efficiency": 0.95,
    "pue": 1.2,
    "power_factor": 0.95,
        "cooling_fraction_of_overhead": 0.85,
    "workload_type": "training",
    "duration_hours": 1,
    "timestep_seconds": 60,
    "random_seed": 42,
}


def test_incomplete_message_does_not_call_programmer(tmp_path: Path) -> None:
    programmer = MockProgrammerLLM()
    designer = MockDesignerLLM()
    pipeline = Pipeline(
        runs_dir=str(tmp_path),
        run_id="pipe-incomplete",
        requirements_llm=MockRequirementsLLM(),
        programmer_llm=programmer,
        designer_llm=designer,
        judge_llm=MockJudgeLLM(),
        analyzer_llm=MockAnalyzerLLM(),
        pcoder_llm=MockPCoderLLM(),
    )
    result = pipeline.run(["Generate an electrical load profile for a 100 MW AI data center."])
    assert result.status == "needs_clarification"
    assert result.questions
    assert result.execution_result is None
    assert programmer.calls == 0
    assert designer.calls == 0


def test_ready_path_runs_programmer_designer_executor(tmp_path: Path) -> None:
    programmer = MockProgrammerLLM()
    designer = MockDesignerLLM()
    pcoder = MockPCoderLLM()
    pipeline = Pipeline(
        runs_dir=str(tmp_path),
        run_id="pipe-ready",
        requirements_llm=MockRequirementsLLM(
            canned=[RequirementsExtraction(extracted_fields=dict(READY_FIELDS))]
        ),
        programmer_llm=programmer,
        designer_llm=designer,
        judge_llm=MockJudgeLLM(),
        analyzer_llm=MockAnalyzerLLM(),
        pcoder_llm=pcoder,
    )
    result = pipeline.run(["Use the complete baseline specification."])
    assert programmer.calls == 1
    assert designer.calls == 1
    assert result.programmer_result is not None
    assert result.designer_result is not None
    assert result.execution_result is not None
    assert result.status in {"success", "tests_failed", "program_failed"}
    if result.status == "success":
        assert result.execution_result.tests_passed is not None
        assert result.execution_result.load_profile_path is not None
        assert result.electrical_validation_result is not None
        assert result.judge_assessment is not None
        assert result.judge_assessment.status in {"completed", "judge_error"}
        assert result.analysis_result is not None
        assert result.analysis_result.status in {"completed", "analysis_error"}
        if (
            result.analysis_result.status == "completed"
            and result.analysis_result.recommended_next_action
            in {"repair_candidate", "improve_candidate", "no_change_needed"}
        ):
            assert result.pcoder_result is not None


def test_run_pcoder_false_skips_pcoder(tmp_path: Path) -> None:
    """Demo path: everything through Analyzer runs, PCoder is never built or called."""
    pcoder = MockPCoderLLM()
    pipeline = Pipeline(
        runs_dir=str(tmp_path),
        run_id="pipe-no-pcoder",
        requirements_llm=MockRequirementsLLM(
            canned=[RequirementsExtraction(extracted_fields=dict(READY_FIELDS))]
        ),
        programmer_llm=MockProgrammerLLM(),
        designer_llm=MockDesignerLLM(),
        judge_llm=MockJudgeLLM(),
        analyzer_llm=MockAnalyzerLLM(),
        pcoder_llm=pcoder,
        run_pcoder=False,
    )
    assert pipeline.pcoder is None
    result = pipeline.run(["Use the complete baseline specification."])
    assert result.status in {"success", "tests_failed", "program_failed"}
    assert result.execution_result is not None
    assert result.electrical_validation_result is not None
    assert result.judge_assessment is not None
    assert result.analysis_result is not None
    assert result.pcoder_result is None
    assert result.stopped_before == "pcoder"
    assert pcoder.calls == 0


def test_generation_failed_stops_before_designer(tmp_path: Path) -> None:
    bad = default_generation()
    programmer = MockProgrammerLLM(
        generation=ProgrammerGeneration(
            source_code="def broken(",
            explanation=bad.explanation,
            dependencies=bad.dependencies,
            assumptions_used=bad.assumptions_used,
            expected_outputs=bad.expected_outputs,
            entrypoint=bad.entrypoint,
        )
    )
    designer = MockDesignerLLM()
    pipeline = Pipeline(
        runs_dir=str(tmp_path),
        run_id="pipe-syntax",
        requirements_llm=MockRequirementsLLM(
            canned=[RequirementsExtraction(extracted_fields=dict(READY_FIELDS))]
        ),
        programmer_llm=programmer,
        designer_llm=designer,
        judge_llm=MockJudgeLLM(),
        analyzer_llm=MockAnalyzerLLM(),
        pcoder_llm=MockPCoderLLM(),
    )
    result = pipeline.run(["Complete spec."])
    assert result.status == "generation_failed"
    assert designer.calls == 0
    assert result.execution_result is None
