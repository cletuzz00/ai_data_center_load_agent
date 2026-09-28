"""SummarizerAgent tests A–H. Offline mock LLM only."""

from __future__ import annotations

from pathlib import Path

from agents.summarizer.agent import SummarizerAgent
from agents.summarizer.context_builder import build_summary_context
from agents.summarizer.prompt_builder import build_summarizer_prompt
from agents.summarizer.providers.mock import MockSummarizerLLM
from tests.selection_agent.helpers import capacity_violation, warning_violation
from tests.summarizer_agent.helpers import (
    make_optimization_result,
    make_selection_result,
    make_spec,
    materialize_evaluation,
)


def _agent(tmp_path: Path, llm: MockSummarizerLLM | None = None) -> SummarizerAgent:
    return SummarizerAgent(
        llm=llm or MockSummarizerLLM(),
        runs_dir=str(tmp_path),
        provider="mock",
        model_name="mock-summarizer",
    )


def test_a_normal_successful_summary(tmp_path: Path) -> None:
    spec = make_spec()
    selected = materialize_evaluation(
        tmp_path, spec, candidate_id="candidate_002", iteration=2, score=100.0
    )
    opt = make_optimization_result(spec, [selected], run_id="sum-run")
    selection = make_selection_result(spec, opt, selected_evaluation=selected)
    result = _agent(tmp_path).summarize(spec, opt, selection)
    assert result.status == "completed"
    assert result.selected_candidate_id == "candidate_002"
    assert result.executive_summary
    assert result.important_metrics
    assert (
        tmp_path / "sum-run" / "summarizer" / result.summary_id / "summary_result.json"
    ).is_file()


def test_b_no_eligible_candidate(tmp_path: Path) -> None:
    spec = make_spec()
    failed = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="candidate_001",
        iteration=1,
        electrical_passed=False,
        score=70.0,
        violations=[capacity_violation()],
    )
    opt = make_optimization_result(spec, [failed], run_id="sum-run")
    selection = make_selection_result(
        spec,
        opt,
        status="no_eligible_candidate",
        selection_reason="no candidate passed hard gates",
    )
    result = _agent(tmp_path).summarize(spec, opt, selection)
    assert result.status == "completed"
    assert result.selected_candidate_id is None
    assert result.selection_status == "no_eligible_candidate"
    assert result.engineering_validation_status == "failed"


def test_c_wrong_llm_candidate_id_ignored(tmp_path: Path) -> None:
    spec = make_spec()
    selected = materialize_evaluation(
        tmp_path, spec, candidate_id="candidate_002", iteration=2
    )
    opt = make_optimization_result(spec, [selected], run_id="sum-run")
    selection = make_selection_result(spec, opt, selected_evaluation=selected)
    llm = MockSummarizerLLM(wrong_selected_candidate_id="candidate_999")
    result = _agent(tmp_path, llm).summarize(spec, opt, selection)
    assert result.selected_candidate_id == "candidate_002"
    assert "candidate_999" in result.selection_summary


def test_d_fail_validation_preserved(tmp_path: Path) -> None:
    spec = make_spec()
    selected = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="candidate_001",
        iteration=1,
        electrical_passed=False,
        score=55.0,
        violations=[capacity_violation()],
        warnings=[warning_violation()],
    )
    selected.hard_gate_passed = True
    opt = make_optimization_result(spec, [selected], run_id="sum-run")
    selection = make_selection_result(spec, opt, selected_evaluation=selected)
    result = _agent(tmp_path).summarize(spec, opt, selection)
    assert result.deterministic_validation_passed is False
    assert result.engineering_validation_status == "failed"


def test_e_offline_mock_provider(tmp_path: Path) -> None:
    spec = make_spec()
    selected = materialize_evaluation(
        tmp_path, spec, candidate_id="candidate_001", iteration=1
    )
    opt = make_optimization_result(spec, [selected], run_id="sum-run")
    selection = make_selection_result(spec, opt, selected_evaluation=selected)
    llm = MockSummarizerLLM()
    result = _agent(tmp_path, llm).summarize(spec, opt, selection)
    assert result.status == "completed"
    assert llm.calls == 1
    assert llm.last_prompt is not None


def test_f_bounded_prompt(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        materialize_evaluation(
            tmp_path,
            spec,
            candidate_id=f"candidate_{i:03d}",
            iteration=i,
            score=float(50 + i),
            warnings=[warning_violation() for _ in range(5)],
        )
        for i in range(1, 30)
    ]
    opt = make_optimization_result(spec, evaluations, run_id="sum-run")
    selection = make_selection_result(spec, opt, selected_evaluation=evaluations[-1])
    context = build_summary_context(spec, opt, selection, evaluations[-1])
    prompt = build_summarizer_prompt(context)
    assert len(prompt) < 200_000
    assert len(context.comparison_snapshot) <= 21


def test_g_prompt_reproducibility(tmp_path: Path) -> None:
    spec = make_spec()
    selected = materialize_evaluation(
        tmp_path, spec, candidate_id="candidate_001", iteration=1
    )
    opt = make_optimization_result(spec, [selected], run_id="sum-run")
    selection = make_selection_result(spec, opt, selected_evaluation=selected)
    context = build_summary_context(spec, opt, selection, selected)
    assert build_summarizer_prompt(context) == build_summarizer_prompt(context)


def test_h_no_csv_dependency(tmp_path: Path) -> None:
    spec = make_spec()
    selected = materialize_evaluation(
        tmp_path, spec, candidate_id="candidate_001", iteration=1, score=88.0
    )
    profile = Path(selected.execution_result.load_profile_path)  # type: ignore[union-attr]
    profile.unlink()
    opt = make_optimization_result(spec, [selected], run_id="sum-run")
    selection = make_selection_result(spec, opt, selected_evaluation=selected)
    result = _agent(tmp_path).summarize(spec, opt, selection)
    assert result.status == "completed"
    names = {m.name for m in result.important_metrics}
    assert "Electrical score" in names
    assert any("Peak facility" in n for n in names)


def test_summary_failed_on_llm_error(tmp_path: Path) -> None:
    spec = make_spec()
    selected = materialize_evaluation(
        tmp_path, spec, candidate_id="candidate_001", iteration=1
    )
    opt = make_optimization_result(spec, [selected], run_id="sum-run")
    selection = make_selection_result(spec, opt, selected_evaluation=selected)
    llm = MockSummarizerLLM(fail=True, fail_message="boom")
    result = _agent(tmp_path, llm).summarize(spec, opt, selection)
    assert result.status == "summary_failed"
    assert result.error_reason == "boom"
    assert result.selected_candidate_id == "candidate_001"
