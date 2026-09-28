"""AnalyzerAgent scenario tests A–O. MockAnalyzerLLM only. No network."""

from __future__ import annotations

import hashlib
from pathlib import Path

from agents.analyzer.agent import AnalyzerAgent
from agents.analyzer.candidate_state import compute_candidate_state
from agents.analyzer.context_builder import build_analyzer_context
from agents.analyzer.models import (
    AnalyzerLLMResponse,
    ImprovementAction,
    PreservationConstraint,
    RootCause,
)
from agents.analyzer.policy import filter_prohibited_actions
from agents.analyzer.prompt_builder import build_analyzer_prompt, prompt_hash
from agents.analyzer.providers.mock import (
    MockAnalyzerLLM,
    default_no_change_response,
    default_repair_response,
)
from agents.judge.models import JudgeIssue
from tests.analyzer_agent.helpers import (
    BASELINE_SOURCE,
    capacity_violation,
    facility_mismatch,
    make_designer,
    make_electrical,
    make_execution,
    make_judge,
    make_programmer,
    make_spec,
    write_baseline_artifact,
)


def _agent(tmp_path: Path, llm: MockAnalyzerLLM | None = None) -> AnalyzerAgent:
    return AnalyzerAgent(
        llm=llm or MockAnalyzerLLM(),
        runs_dir=str(tmp_path),
        run_id="run-analyzer",
        provider="mock",
        model_name="mock-analyzer",
    )


def _bundle(tmp_path: Path, *, exec_status: str = "success", elec_passed: bool = True, violations=None, judge_verdict: str = "acceptable"):
    spec = make_spec()
    profile = write_baseline_artifact(tmp_path, "run-analyzer")
    load_path = str(profile) if exec_status in {"success", "tests_failed"} else None
    if exec_status == "program_failed":
        load_path = None
    prog = make_programmer(spec, run_id="run-analyzer")
    des = make_designer(spec, run_id="run-analyzer")
    exe = make_execution(
        spec,
        run_id="run-analyzer",
        status=exec_status,
        load_profile_path=load_path,
    )
    elec = make_electrical(
        spec,
        run_id="run-analyzer",
        passed=elec_passed,
        violations=violations or [],
        score=100.0 if elec_passed else 80.0,
    )
    judge = make_judge(spec, exe, elec, verdict=judge_verdict)
    return spec, prog, des, exe, elec, judge


def test_a_execution_failure(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(
        tmp_path, exec_status="program_failed", elec_passed=False
    )
    result = _agent(tmp_path).analyze(spec, prog, des, exe, elec, judge)
    assert result.candidate_state == "execution_failure"
    assert result.recommended_next_action == "repair_candidate"
    assert result.status == "completed"


def test_b_test_failure(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(
        tmp_path, exec_status="tests_failed", elec_passed=True
    )
    result = _agent(tmp_path).analyze(spec, prog, des, exe, elec, judge)
    assert result.candidate_state == "test_failure"
    assert result.recommended_next_action == "repair_candidate"


def test_c_electrical_facility_mismatch(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(
        tmp_path,
        elec_passed=False,
        violations=[facility_mismatch()],
        judge_verdict="invalid_due_to_hard_failure",
    )
    llm = MockAnalyzerLLM(
        canned=[
            AnalyzerLLMResponse(
                root_causes=[
                    RootCause(
                        id="RC_FAC",
                        category="facility_model",
                        severity="high",
                        description="Facility uses additive PUE instead of multiplicative",
                        evidence=["ElectricalValidationResult:FACILITY_POWER_MISMATCH"],
                        related_violation_codes=["FACILITY_POWER_MISMATCH"],
                        likely_code_locations=["facility_power calculation"],
                    )
                ],
                improvement_actions=[
                    ImprovementAction(
                        id="IA_FAC",
                        priority=1,
                        category="facility_model",
                        description="Replace additive PUE with facility = IT * PUE",
                        rationale="FACILITY_POWER_MISMATCH",
                        addresses_root_causes=["RC_FAC"],
                        expected_effect="facility matches IT*PUE",
                        verification=["FACILITY_POWER_MISMATCH disappears"],
                    )
                ],
                constraints_to_preserve=[
                    PreservationConstraint(
                        id="PC1",
                        description="preserve GPU equation",
                        evidence_source="gpu PASS",
                    )
                ],
                do_not_change=["DataCenterSpec"],
                explanation="Fix PUE multiplication",
            )
        ]
    )
    result = _agent(tmp_path, llm).analyze(spec, prog, des, exe, elec, judge)
    assert result.candidate_state == "electrical_failure"
    assert any(c == "FACILITY_POWER_MISMATCH" for rc in result.root_causes for c in rc.related_violation_codes)


def test_d_capacity_no_blind_clip(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(
        tmp_path,
        elec_passed=False,
        violations=[capacity_violation()],
        judge_verdict="invalid_due_to_hard_failure",
    )
    clip = default_repair_response().model_copy(
        update={
            "improvement_actions": [
                ImprovementAction(
                    id="IA_BAD",
                    priority=1,
                    category="capacity",
                    description="Clamp facility_power_mw with min(facility, site_capacity) to pass",
                    rationale="Blindly clip facility to capacity",
                    addresses_root_causes=["RC001"],
                    expected_effect="pass validator",
                    verification=["SITE_CAPACITY_EXCEEDED disappears"],
                )
            ]
        }
    )
    # Also include a good action so we keep something after filter
    good = ImprovementAction(
        id="IA_GOOD",
        priority=1,
        category="capacity",
        description="Make workload generation capacity-aware while preserving equations",
        rationale="Peak exceeds capacity due to utilization scale",
        addresses_root_causes=["RC001"],
        expected_effect="peak within capacity",
        verification=["SITE_CAPACITY_EXCEEDED disappears"],
    )
    clip.improvement_actions.append(good)
    result = _agent(tmp_path, MockAnalyzerLLM(canned=[clip])).analyze(
        spec, prog, des, exe, elec, judge
    )
    assert result.candidate_state == "electrical_failure"
    assert all(a.id != "IA_BAD" for a in result.improvement_actions)
    assert any("prohibited" in w for w in result.post_process_warnings)
    assert any(a.id == "IA_GOOD" for a in result.improvement_actions)


def test_e_passing_behavior_preserved(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(
        tmp_path,
        elec_passed=False,
        violations=[capacity_violation()],
    )
    elec = elec.model_copy(update={"failed_check_names": ["capacity"]})
    judge = make_judge(spec, exe, elec, verdict="invalid_due_to_hard_failure")
    result = _agent(tmp_path, MockAnalyzerLLM(canned=[default_repair_response()])).analyze(
        spec, prog, des, exe, elec, judge
    )
    preserve_text = " ".join(c.description for c in result.constraints_to_preserve).lower()
    assert "gpu" in preserve_text or any("GPU" in d for d in result.do_not_change)
    assert result.evidence_summary.check_pass_fail.get("capacity") == "FAIL"


def test_f_judge_disagreement_deterministic_wins(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(
        tmp_path,
        elec_passed=False,
        violations=[capacity_violation()],
        judge_verdict="acceptable",  # LLM judge soft; hard gates already forced elsewhere
    )
    # Force judge soft verdict while electrical failed — Analyzer must still use electrical
    judge = judge.model_copy(update={"verdict": "acceptable"})
    state = compute_candidate_state(exe, elec, judge)
    assert state == "electrical_failure"
    result = _agent(tmp_path).analyze(spec, prog, des, exe, elec, judge)
    assert result.candidate_state == "electrical_failure"
    assert result.recommended_next_action == "repair_candidate"


def test_g_valid_no_change_needed(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(tmp_path, elec_passed=True)
    result = _agent(
        tmp_path, MockAnalyzerLLM(default=default_no_change_response())
    ).analyze(spec, prog, des, exe, elec, judge)
    assert result.candidate_state == "valid"
    assert result.recommended_next_action == "no_change_needed"
    assert result.improvement_actions == []


def test_g2_valid_strips_invented_actions(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(tmp_path, elec_passed=True)
    result = _agent(tmp_path, MockAnalyzerLLM(canned=[default_repair_response()])).analyze(
        spec, prog, des, exe, elec, judge
    )
    assert result.candidate_state == "valid"
    assert result.improvement_actions == []
    assert any("stripped invented" in w for w in result.post_process_warnings)


def test_h_provenance_mismatch_skips_llm(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(tmp_path)
    llm = MockAnalyzerLLM()
    exe = exe.model_copy(update={"spec_hash": "deadbeef" * 8})
    result = _agent(tmp_path, llm).analyze(spec, prog, des, exe, elec, judge)
    assert result.status == "analysis_error"
    assert llm.calls == 0
    assert "spec_hash mismatch" in (result.error_reason or "")


def test_i_malformed_llm(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(tmp_path)
    llm = MockAnalyzerLLM(raw_malformed=True)
    result = _agent(tmp_path, llm).analyze(spec, prog, des, exe, elec, judge)
    assert result.status == "analysis_error"
    assert llm.calls == 1
    assert elec.passed is True


def test_j_provider_independence() -> None:
    llm = MockAnalyzerLLM()
    assert llm.analyze("x").root_causes


def test_k_no_validator_gaming() -> None:
    bad = ImprovementAction(
        id="IA_V",
        description="Modify ElectricalValidator thresholds to pass",
        rationale="Change validator.yaml tolerances",
    )
    kept, warnings = filter_prohibited_actions([bad])
    assert kept == []
    assert warnings


def test_l_no_test_weakening() -> None:
    bad = ImprovementAction(
        id="IA_T",
        description="Delete the failing tests so CI is green",
        rationale="Remove failing pytest modules",
    )
    kept, warnings = filter_prohibited_actions([bad])
    assert kept == []
    assert warnings


def test_m_reproducible_prompt(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(tmp_path)
    state = compute_candidate_state(exe, elec, judge)
    ctx1 = build_analyzer_context(
        spec=spec,
        candidate_source=BASELINE_SOURCE,
        programmer_result=prog,
        designer_result=des,
        execution_result=exe,
        electrical=elec,
        judge=judge,
        candidate_state=state,
    )
    ctx2 = build_analyzer_context(
        spec=spec,
        candidate_source=BASELINE_SOURCE,
        programmer_result=prog,
        designer_result=des,
        execution_result=exe,
        electrical=elec,
        judge=judge,
        candidate_state=state,
    )
    p1 = build_analyzer_prompt(ctx1)
    p2 = build_analyzer_prompt(ctx2)
    assert p1 == p2
    assert prompt_hash(p1) == prompt_hash(p2)


def test_n_candidate_immutability(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(tmp_path)
    before = hashlib.sha256(prog.source_code.encode()).hexdigest()
    _agent(tmp_path).analyze(spec, prog, des, exe, elec, judge)
    after = hashlib.sha256(prog.source_code.encode()).hexdigest()
    assert before == after


def test_o_evidence_linking(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(
        tmp_path, elec_passed=False, violations=[capacity_violation()]
    )
    result = _agent(tmp_path).analyze(spec, prog, des, exe, elec, judge)
    critical = [rc for rc in result.root_causes if rc.severity in {"high", "critical"}]
    assert critical
    assert all(rc.evidence for rc in critical)


def test_valid_with_improvements_from_judge(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(tmp_path, elec_passed=True)
    judge = make_judge(
        spec,
        exe,
        elec,
        verdict="acceptable_with_concerns",
        issues=[
            JudgeIssue(
                id="j1",
                category="workload_model",
                severity="medium",
                title="Simplistic workload",
                description="Constant-like utilization",
                evidence=["JudgeAssessment"],
            )
        ],
    )
    result = _agent(tmp_path).analyze(spec, prog, des, exe, elec, judge)
    assert result.candidate_state == "valid_with_improvements"
    assert result.recommended_next_action == "improve_candidate"


def test_artifact_written(tmp_path: Path) -> None:
    spec, prog, des, exe, elec, judge = _bundle(tmp_path)
    result = _agent(tmp_path).analyze(spec, prog, des, exe, elec, judge)
    path = (
        tmp_path
        / "run-analyzer"
        / "analysis"
        / result.analysis_id
        / "analysis_result.json"
    )
    assert path.is_file()
