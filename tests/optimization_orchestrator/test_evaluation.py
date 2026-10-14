"""CandidateEvaluator sequencing, failure routing, and real-executor wiring."""

from __future__ import annotations

from pathlib import Path

from agents.analyzer.agent import AnalyzerAgent
from agents.analyzer.providers.mock import MockAnalyzerLLM
from engine.executor.executor import CodeExecutor
from agents.judge.agent import JudgeAgent
from agents.judge.providers.mock import MockJudgeLLM
from engine.optimization.evaluation import (
    CandidateEvaluator,
    synthetic_analysis_result,
    synthetic_judge_assessment,
)
from agents.pcoder.hashing import sha256_text
from tests.executor.helpers import (
    fixture_source,
    install_designer_tests,
    install_programmer_baseline,
)
from tests.executor.helpers import make_designer as make_executor_designer
from tests.executor.helpers import make_programmer as make_executor_programmer
from tests.executor.helpers import ready_spec
from tests.judge_agent.helpers import capacity_violation, make_electrical, make_execution
from tests.optimization_orchestrator.helpers import (
    ExecutionScript,
    ScriptedExecutor,
    ScriptedValidator,
    all_pass,
    capacity_failure,
    make_baseline,
    make_designer,
    make_spec,
    variant_source,
)
from engine.validation.validator import ElectricalValidator


def _evaluator(
    tmp_path: Path,
    *,
    executor: object,
    validator: object,
    judge_llm: MockJudgeLLM | None = None,
    analyzer_llm: MockAnalyzerLLM | None = None,
    run_id: str = "eval-run",
) -> CandidateEvaluator:
    return CandidateEvaluator(
        executor=executor,  # type: ignore[arg-type]
        validator=validator,  # type: ignore[arg-type]
        judge=JudgeAgent(
            llm=judge_llm or MockJudgeLLM(),
            runs_dir=str(tmp_path),
            run_id=run_id,
        ),
        analyzer=AnalyzerAgent(
            llm=analyzer_llm or MockAnalyzerLLM(),
            runs_dir=str(tmp_path),
            run_id=run_id,
        ),
        runs_dir=str(tmp_path),
        run_id=run_id,
    )


def test_evaluate_runs_components_in_order(tmp_path: Path) -> None:
    spec = make_spec()
    log: list[str] = []
    executor = ScriptedExecutor(log=log)
    validator = ScriptedValidator(default=capacity_failure(), log=log)
    evaluator = _evaluator(tmp_path, executor=executor, validator=validator)
    evaluation = evaluator.evaluate(
        spec=spec,
        baseline=make_baseline(spec, run_id="eval-run"),
        designer_result=make_designer(spec, run_id="eval-run"),
        candidate_id="candidate_001",
        candidate_source=variant_source("X"),
        iteration=1,
        source_candidate_id="baseline",
        analysis_source_candidate_id="baseline",
        generation_id="pcoder_abc",
    )
    assert log == ["executor:candidate_001", "validator:execution_001"]
    assert evaluation.candidate_hash == sha256_text(variant_source("X"))
    assert evaluation.iteration == 1
    assert evaluation.source_candidate_id == "baseline"
    assert evaluation.generation_id == "pcoder_abc"
    assert evaluation.evaluation_id.startswith("evaluation_")
    assert evaluation.execution_result is not None
    assert evaluation.electrical_validation is not None
    assert evaluation.judge_assessment is not None
    assert evaluation.analysis_result is not None


def test_candidate_source_is_passed_to_executor(tmp_path: Path) -> None:
    spec = make_spec()
    executor = ScriptedExecutor()
    evaluator = _evaluator(
        tmp_path,
        executor=executor,
        validator=ScriptedValidator(default=all_pass()),
    )
    evaluator.evaluate(
        spec=spec,
        baseline=make_baseline(spec, run_id="eval-run"),
        designer_result=make_designer(spec, run_id="eval-run"),
        candidate_id="candidate_007",
        candidate_source=variant_source("Y"),
        iteration=7,
    )
    assert executor.calls == [("candidate_007", variant_source("Y"))]


def test_analyzer_receives_candidate_id(tmp_path: Path) -> None:
    spec = make_spec()
    evaluator = _evaluator(
        tmp_path,
        executor=ScriptedExecutor(),
        validator=ScriptedValidator(default=capacity_failure()),
    )
    evaluation = evaluator.evaluate(
        spec=spec,
        baseline=make_baseline(spec, run_id="eval-run"),
        designer_result=make_designer(spec, run_id="eval-run"),
        candidate_id="candidate_003",
        candidate_source=variant_source("Z"),
        iteration=3,
    )
    analysis = evaluation.analysis_result
    assert analysis is not None
    # PCoder lineage depends on this candidate_id, not the programmer generation id.
    assert analysis.candidate_id == "candidate_003"
    assert analysis.candidate_source_hash == sha256_text(variant_source("Z"))


def test_execution_failure_reports_no_equation_checks(tmp_path: Path) -> None:
    spec = make_spec()
    validator = ScriptedValidator(default=all_pass())
    evaluator = _evaluator(
        tmp_path,
        executor=ScriptedExecutor(
            [ExecutionScript(status="program_failed", has_profile=False)]
        ),
        validator=validator,
    )
    evaluation = evaluator.evaluate(
        spec=spec,
        baseline=make_baseline(spec, run_id="eval-run"),
        designer_result=make_designer(spec, run_id="eval-run"),
        candidate_id="baseline",
        candidate_source=make_baseline(spec).source_code,
        iteration=0,
    )
    electrical = evaluation.electrical_validation
    assert electrical is not None
    assert electrical.status == "validation_error"
    assert electrical.checks_total == 0
    assert evaluation.evaluation_status == "execution_failed"


def test_judge_disabled_skips_llm(tmp_path: Path) -> None:
    spec = make_spec()
    judge_llm = MockJudgeLLM()
    evaluator = _evaluator(
        tmp_path,
        executor=ScriptedExecutor(),
        validator=ScriptedValidator(default=all_pass()),
        judge_llm=judge_llm,
    )
    evaluation = evaluator.evaluate(
        spec=spec,
        baseline=make_baseline(spec, run_id="eval-run"),
        designer_result=make_designer(spec, run_id="eval-run"),
        candidate_id="baseline",
        candidate_source=make_baseline(spec).source_code,
        iteration=0,
        run_judge=False,
    )
    assert judge_llm.calls == 0
    judge = evaluation.judge_assessment
    assert judge is not None
    assert judge.model_name == "hard-gates-only"
    assert evaluation.analysis_result is not None
    assert evaluation.analysis_result.status == "completed"


def test_analyzer_failure_uses_deterministic_completed_fallback(tmp_path: Path) -> None:
    spec = make_spec()
    evaluator = _evaluator(
        tmp_path,
        executor=ScriptedExecutor(),
        validator=ScriptedValidator(default=capacity_failure()),
        analyzer_llm=MockAnalyzerLLM(raise_error=RuntimeError("analyzer offline")),
    )
    evaluation = evaluator.evaluate(
        spec=spec,
        baseline=make_baseline(spec, run_id="eval-run"),
        designer_result=make_designer(spec, run_id="eval-run"),
        candidate_id="candidate_001",
        candidate_source=variant_source("fallback"),
        iteration=0,
    )
    analysis = evaluation.analysis_result
    assert analysis is not None
    assert analysis.status == "completed"
    assert analysis.model_provider == "deterministic"
    assert analysis.recommended_next_action == "repair_candidate"
    assert analysis.root_causes
    assert analysis.improvement_actions
    assert any("deterministic fallback" in w for w in evaluation.warnings)
    assert evaluation.evaluation_status == "completed"


def test_synthetic_analysis_result_seeds_from_hard_gates() -> None:
    spec = make_spec()
    execution = make_execution(spec, status="success")
    electrical = make_electrical(spec, passed=False, violations=[capacity_violation()])
    judge = synthetic_judge_assessment(execution, electrical)
    analysis = synthetic_analysis_result(
        execution=execution,
        electrical=electrical,
        judge_assessment=judge,
        candidate_id="baseline",
        candidate_source="def generate_load_profile(spec):\n    return None\n",
        reason="analyzer offline",
    )
    assert analysis.status == "completed"
    assert analysis.candidate_state == "electrical_failure"
    assert analysis.recommended_next_action == "repair_candidate"
    assert any(
        "SITE_CAPACITY_EXCEEDED" in code
        for rc in analysis.root_causes
        for code in rc.related_violation_codes
    )


def test_synthetic_assessment_follows_hard_gates() -> None:
    spec = make_spec()
    passing = synthetic_judge_assessment(
        make_execution(spec, status="success"),
        make_electrical(spec, passed=True),
    )
    failing = synthetic_judge_assessment(
        make_execution(spec, status="tests_failed"),
        make_electrical(spec, passed=True),
    )
    assert passing.verdict == "acceptable"
    assert passing.status == "completed"
    assert failing.verdict == "invalid_due_to_hard_failure"


def test_real_executor_runs_candidate_source_not_baseline(tmp_path: Path) -> None:
    """End-to-end wiring: the candidate source, not baseline.py, is executed."""
    run_id = "eval-real"
    spec = ready_spec()
    failing_baseline = fixture_source("fail_baseline.py")
    candidate = fixture_source("ok_baseline.py")
    baseline_path = install_programmer_baseline(tmp_path, run_id, failing_baseline)
    test_files = install_designer_tests(tmp_path, run_id, "ok_tests")
    programmer = make_executor_programmer(
        spec,
        run_id=run_id,
        output_file=str(baseline_path),
        source=failing_baseline,
    )
    designer = make_executor_designer(spec, run_id=run_id, generated_test_files=test_files)
    evaluator = CandidateEvaluator(
        executor=CodeExecutor(runs_dir=str(tmp_path), run_id=run_id),
        validator=ElectricalValidator(runs_dir=str(tmp_path)),
        judge=JudgeAgent(llm=MockJudgeLLM(), runs_dir=str(tmp_path), run_id=run_id),
        analyzer=AnalyzerAgent(
            llm=MockAnalyzerLLM(), runs_dir=str(tmp_path), run_id=run_id
        ),
        runs_dir=str(tmp_path),
        run_id=run_id,
    )
    evaluation = evaluator.evaluate(
        spec=spec,
        baseline=programmer,
        designer_result=designer,
        candidate_id="candidate_001",
        candidate_source=candidate,
        iteration=1,
        source_candidate_id="baseline",
    )
    execution = evaluation.execution_result
    assert execution is not None
    assert execution.status == "success"
    assert execution.load_profile_path is not None
    workspace_program = (
        tmp_path / run_id / "executions" / execution.execution_id / "workspace" / "baseline.py"
    )
    assert workspace_program.read_text(encoding="utf-8") == candidate
    assert baseline_path.read_text(encoding="utf-8") == failing_baseline
    electrical = evaluation.electrical_validation
    assert electrical is not None
    # The fixture CSV lacks required columns, so the real validator fails it.
    assert electrical.passed is False
    assert evaluation.hard_gate_passed is False
    assert evaluation.analysis_result is not None
    assert evaluation.analysis_result.status == "completed"
