"""JudgeAgent scenario tests A–O. MockJudgeLLM only. No network."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from agents.judge.agent import JudgeAgent
from agents.judge.context_builder import build_judge_context, truncate_text
from agents.judge.hard_gates import (
    build_hard_gate_summary,
    clamp_confidence,
    finalize_verdict,
    is_hard_failure,
)
from agents.judge.models import (
    JudgeIssue,
    JudgeRecommendation,
    RequirementCoverageAssessment,
    RequirementCoverageItem,
    TestAssessment,
)
from agents.judge.prompt_builder import build_judge_prompt, prompt_hash
from agents.judge.providers.mock import MockJudgeLLM, default_successful_response
from tests.judge_agent.helpers import (
    BASELINE_SOURCE,
    capacity_violation,
    make_designer,
    make_electrical,
    make_execution,
    make_programmer,
    make_spec,
    write_baseline_artifact,
)


def _agent(tmp_path: Path, llm: MockJudgeLLM | None = None) -> JudgeAgent:
    return JudgeAgent(
        llm=llm or MockJudgeLLM(),
        runs_dir=str(tmp_path),
        run_id="run-judge",
        provider="mock",
        model_name="mock-judge",
    )


def test_a_successful_candidate(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    result = _agent(tmp_path).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, load_profile_path=str(profile)),
        make_electrical(spec, passed=True),
    )
    assert result.status == "completed"
    assert result.verdict == "acceptable"
    assert result.hard_gate_summary.electrical_validation_passed is True
    assert result.confidence == pytest.approx(0.85)


def test_b_electrical_hard_failure_overrides_llm(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    llm = MockJudgeLLM(
        canned=[
            default_successful_response().model_copy(
                update={"proposed_verdict": "acceptable"}
            )
        ]
    )
    result = _agent(tmp_path, llm).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, load_profile_path=str(profile)),
        make_electrical(
            spec, passed=False, score=84.0, violations=[capacity_violation()]
        ),
    )
    assert result.status == "completed"
    assert result.verdict == "invalid_due_to_hard_failure"
    assert any("overridden by hard failure" in w for w in result.post_process_warnings)
    assert llm.calls == 1


def test_c_program_execution_failure(tmp_path: Path) -> None:
    spec = make_spec()
    llm = MockJudgeLLM(
        canned=[
            default_successful_response().model_copy(
                update={"proposed_verdict": "acceptable"}
            )
        ]
    )
    result = _agent(tmp_path, llm).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, status="program_failed", load_profile_path=None),
        make_electrical(spec, passed=False, score=0.0),
    )
    assert result.verdict == "invalid_due_to_hard_failure"
    assert result.hard_gate_summary.program_executed_successfully is False


def test_d_test_failure(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    llm = MockJudgeLLM(
        canned=[
            default_successful_response().model_copy(
                update={"proposed_verdict": "acceptable"}
            )
        ]
    )
    result = _agent(tmp_path, llm).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, status="tests_failed", load_profile_path=str(profile)),
        make_electrical(spec, passed=True),
    )
    assert result.hard_gate_summary.tests_passed is False
    assert result.verdict == "invalid_due_to_hard_failure"


def test_e_requirement_omission(tmp_path: Path) -> None:
    spec = make_spec(max_ramp_mw_per_min=5.0)
    profile = write_baseline_artifact(tmp_path, "run-judge")
    response = default_successful_response().model_copy(
        update={
            "proposed_verdict": "needs_improvement",
            "requirement_coverage": RequirementCoverageAssessment(
                items=[
                    RequirementCoverageItem(
                        field="max_ramp_mw_per_min",
                        status="not_implemented",
                        evidence="baseline.py never references max_ramp_mw_per_min",
                    )
                ],
                missing_requirements=["max_ramp_mw_per_min"],
            ),
            "issues": [
                JudgeIssue(
                    id="issue_ramp",
                    category="requirements",
                    severity="high",
                    title="Ramp limit ignored",
                    description="Spec sets max_ramp_mw_per_min but baseline ignores it",
                    evidence=["DataCenterSpec.max_ramp_mw_per_min", "baseline.py"],
                    affected_requirements=["max_ramp_mw_per_min"],
                    suggested_action="Enforce ramp constraint",
                )
            ],
        }
    )
    result = _agent(tmp_path, MockJudgeLLM(canned=[response])).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, load_profile_path=str(profile)),
        make_electrical(spec, passed=True),
    )
    assert result.verdict == "needs_improvement"
    assert any(i.category == "requirements" for i in result.issues)
    assert "max_ramp_mw_per_min" in result.requirement_coverage.missing_requirements


def test_f_weak_tests(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    response = default_successful_response().model_copy(
        update={
            "proposed_verdict": "acceptable_with_concerns",
            "test_assessment": TestAssessment(
                tests_relevant_to_spec=False,
                major_requirements_tested=False,
                important_gaps=["no equation tests", "no column contract tests"],
                comments=["Only file-existence checks"],
            ),
        }
    )
    result = _agent(tmp_path, MockJudgeLLM(canned=[response])).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec, weak_tests=True),
        make_execution(spec, load_profile_path=str(profile)),
        make_electrical(spec, passed=True),
    )
    assert result.test_assessment.important_gaps
    assert result.verdict == "acceptable_with_concerns"


def test_g_provenance_mismatch_skips_llm(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    llm = MockJudgeLLM()
    exe = make_execution(spec, load_profile_path=str(profile))
    exe = exe.model_copy(update={"spec_hash": "deadbeef" * 8})
    result = _agent(tmp_path, llm).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        exe,
        make_electrical(spec, passed=True),
    )
    assert result.status == "judge_error"
    assert llm.calls == 0
    assert result.error_reason is not None
    assert "spec_hash mismatch" in result.error_reason


def test_h_malformed_llm_output(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    llm = MockJudgeLLM(raw_malformed=True)
    elec = make_electrical(spec, passed=True)
    result = _agent(tmp_path, llm).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, load_profile_path=str(profile)),
        elec,
    )
    assert result.status == "judge_error"
    assert elec.passed is True
    assert llm.calls == 1


def test_i_provider_independence_no_network() -> None:
    llm = MockJudgeLLM()
    assert llm.evaluate_candidate("prompt").proposed_verdict == "acceptable"


def test_j_hard_gate_enforcement_matrix() -> None:
    for proposed in (
        "acceptable",
        "acceptable_with_concerns",
        "needs_improvement",
        "invalid_due_to_hard_failure",
    ):
        verdict, _ = finalize_verdict(proposed, hard_failure=True)
        assert verdict == "invalid_due_to_hard_failure"


def test_k_context_limits_truncation() -> None:
    text, truncated = truncate_text("x" * 1000, 100)
    assert truncated is True
    assert "TRUNCATED" in text
    spec = make_spec()
    hard = build_hard_gate_summary(make_execution(spec), make_electrical(spec))
    huge = "print('hi')\n" * 50_000
    ctx = build_judge_context(
        spec=spec,
        programmer_result=make_programmer(spec),
        designer_result=make_designer(spec),
        execution_result=make_execution(spec),
        electrical=make_electrical(spec),
        hard_gates=hard,
        baseline_source=huge,
        max_source_chars=500,
    )
    assert ctx.source_truncated is True
    assert "TRUNCATED" in build_judge_prompt(ctx)


def test_l_prompt_reproducibility() -> None:
    spec = make_spec()
    hard = build_hard_gate_summary(make_execution(spec), make_electrical(spec))
    kwargs = dict(
        spec=spec,
        programmer_result=make_programmer(spec),
        designer_result=make_designer(spec),
        execution_result=make_execution(spec),
        electrical=make_electrical(spec),
        hard_gates=hard,
        baseline_source=BASELINE_SOURCE,
    )
    p1 = build_judge_prompt(build_judge_context(**kwargs))
    p2 = build_judge_prompt(build_judge_context(**kwargs))
    assert p1 == p2
    assert prompt_hash(p1) == prompt_hash(p2)


def test_m_judge_does_not_mutate_artifacts(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    baseline = profile.parent.parent / "baseline.py"
    before_b = hashlib.sha256(baseline.read_bytes()).hexdigest()
    before_p = hashlib.sha256(profile.read_bytes()).hexdigest()
    _agent(tmp_path).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, load_profile_path=str(profile)),
        make_electrical(spec, passed=True),
    )
    assert hashlib.sha256(baseline.read_bytes()).hexdigest() == before_b
    assert hashlib.sha256(profile.read_bytes()).hexdigest() == before_p


def test_n_confidence_bounds() -> None:
    clamped, warnings = clamp_confidence(1.7)
    assert clamped == 1.0
    assert warnings


def test_o_evidence_preservation(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    response = default_successful_response().model_copy(
        update={
            "proposed_verdict": "acceptable",
            "issues": [
                JudgeIssue(
                    id="cap",
                    category="electrical",
                    severity="critical",
                    title="Capacity",
                    description="Exceeds capacity",
                    evidence=["ElectricalValidationResult:SITE_CAPACITY_EXCEEDED"],
                    deterministic_reference="SITE_CAPACITY_EXCEEDED",
                )
            ],
            "recommendations": [
                JudgeRecommendation(
                    priority="high",
                    target="analyzer",
                    description="Investigate capacity",
                    rationale="Hard violation",
                    related_issue_ids=["cap"],
                )
            ],
        }
    )
    result = _agent(tmp_path, MockJudgeLLM(canned=[response])).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, load_profile_path=str(profile)),
        make_electrical(
            spec, passed=False, score=80.0, violations=[capacity_violation()]
        ),
    )
    assert result.verdict == "invalid_due_to_hard_failure"
    assert any(
        "SITE_CAPACITY_EXCEEDED" in e for i in result.issues for e in i.evidence
    )
    assert "SITE_CAPACITY_EXCEEDED" in result.electrical_interpretation.important_violations


def test_hard_gates_unit() -> None:
    spec = make_spec()
    summary = build_hard_gate_summary(
        make_execution(spec, status="success"),
        make_electrical(spec, passed=True),
    )
    assert is_hard_failure(summary) is False
    bad = build_hard_gate_summary(
        make_execution(spec, status="success"),
        make_electrical(spec, passed=False, violations=[capacity_violation()]),
    )
    assert is_hard_failure(bad) is True


def test_assessment_artifact_written(tmp_path: Path) -> None:
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-judge")
    result = _agent(tmp_path).evaluate(
        spec,
        make_programmer(spec),
        make_designer(spec),
        make_execution(spec, load_profile_path=str(profile)),
        make_electrical(spec, passed=True),
    )
    path = tmp_path / "run-judge" / "judge" / result.judge_id / "judge_assessment.json"
    assert path.is_file()
