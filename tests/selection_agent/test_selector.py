"""CandidateSelector acceptance tests A–Q. Offline only. No LLM / network."""

from __future__ import annotations

from pathlib import Path

from engine.optimization.models import BASELINE_CANDIDATE_ID
from agents.pcoder.hashing import sha256_text
from engine.selection.policy import policy_hash
from engine.selection.selector import CandidateSelector
from engine.selection.storage import load_selection_result
from tests.selection_agent.helpers import (
    capacity_violation,
    invalid_electrical_eval,
    make_evaluation,
    make_optimization_result,
    make_spec,
    policy,
    valid_eval,
)


def _select(tmp_path: Path, result, *, pol=None, spec=None):
    selector = CandidateSelector(runs_dir=str(tmp_path), persist=True)
    return selector.select(result, spec=spec or make_spec(), policy=pol or policy())


# --- TEST A — one eligible candidate ---
def test_a_one_eligible_candidate(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        invalid_electrical_eval(spec, "baseline", 0),
        valid_eval(spec, "candidate_001", 1, score=100.0),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    assert result.status == "selected"
    assert result.selected_candidate_id == "candidate_001"


# --- TEST B — baseline wins ---
def test_b_baseline_wins(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(spec, BASELINE_CANDIDATE_ID, 0, score=100.0),
        valid_eval(spec, "candidate_001", 1, score=95.0),
        invalid_electrical_eval(spec, "candidate_002", 2),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    assert result.status == "selected"
    assert result.selected_candidate_id == BASELINE_CANDIDATE_ID


# --- TEST C — newest candidate is worse ---
def test_c_newest_is_not_auto_selected(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(spec, BASELINE_CANDIDATE_ID, 0, score=95.0),
        valid_eval(spec, "candidate_001", 1, score=100.0),
        valid_eval(spec, "candidate_002", 2, score=73.0),
        valid_eval(spec, "candidate_003", 3, score=88.0),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    assert result.selected_candidate_id == "candidate_001"
    assert result.selected_candidate_id != "candidate_003"


# --- TEST D — high-score invalid candidate ---
def test_d_high_score_invalid_excluded(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        invalid_electrical_eval(spec, "candidate_001", 1, score=99.0),
        valid_eval(spec, "candidate_002", 2, score=90.0),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    assert result.selected_candidate_id == "candidate_002"
    excluded = {
        e.candidate_id: e.exclusion_reasons
        for e in result.eligibility_results
        if not e.eligible
    }
    assert "candidate_001" in excluded
    assert "ELECTRICAL_VALIDATION_FAILED" in excluded["candidate_001"]


# --- TEST E — all invalid ---
def test_e_all_invalid(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        invalid_electrical_eval(spec, BASELINE_CANDIDATE_ID, 0),
        invalid_electrical_eval(spec, "candidate_001", 1),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    assert result.status == "no_eligible_candidate"
    assert result.selected_candidate_id is None
    assert result.best_diagnostic_candidate_id is not None
    assert all(not e.eligible for e in result.eligibility_results)


# --- TEST F — missing artifact ---
def test_f_missing_load_profile(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        make_evaluation(
            spec,
            candidate_id="candidate_001",
            iteration=1,
            load_profile_path=None,
            execution_status="success",
        ),
        valid_eval(spec, "candidate_002", 2, score=90.0),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    excluded = next(
        e for e in result.eligibility_results if e.candidate_id == "candidate_001"
    )
    assert excluded.eligible is False
    assert "MISSING_LOAD_PROFILE" in excluded.exclusion_reasons
    assert result.selected_candidate_id == "candidate_002"


# --- TEST G — tests fail ---
def test_g_tests_failed(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        make_evaluation(
            spec,
            candidate_id="candidate_001",
            iteration=1,
            execution_status="tests_failed",
            electrical_passed=True,
            score=100.0,
        ),
        valid_eval(spec, "candidate_002", 2, score=90.0),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    excluded = next(
        e for e in result.eligibility_results if e.candidate_id == "candidate_001"
    )
    assert "TESTS_FAILED" in excluded.exclusion_reasons
    assert result.selected_candidate_id == "candidate_002"


# --- TEST H — Judge disagreement ---
def test_h_judge_cannot_override_electrical_fail(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        make_evaluation(
            spec,
            candidate_id="candidate_001",
            iteration=1,
            electrical_passed=False,
            score=100.0,
            violations=[capacity_violation()],
            judge_verdict="acceptable",
        ),
        valid_eval(spec, "candidate_002", 2, score=90.0, judge_verdict="needs_improvement"),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    assert result.selected_candidate_id == "candidate_002"
    excluded = next(
        e for e in result.eligibility_results if e.candidate_id == "candidate_001"
    )
    assert excluded.eligible is False


# --- TEST I — deterministic tie ---
def test_i_stable_id_tiebreak(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(
            spec,
            "candidate_002",
            2,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
        ),
        valid_eval(
            spec,
            "candidate_001",
            1,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
        ),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    assert result.selected_candidate_id == "candidate_001"
    assert "tie-break" in result.selection_reason.lower() or "candidate_001" in result.selection_reason


# --- TEST J — float tolerance ---
def test_j_float_tolerance(tmp_path: Path) -> None:
    spec = make_spec()
    pol = policy(tie_tolerance=1e-4)
    evaluations = [
        valid_eval(
            spec,
            "candidate_002",
            2,
            score=100.0000000001,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
        ),
        valid_eval(
            spec,
            "candidate_001",
            1,
            score=99.9999999997,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            runtime=1.0,
        ),
    ]
    result = _select(
        tmp_path,
        make_optimization_result(spec, evaluations),
        pol=pol,
        spec=spec,
    )
    assert result.selected_candidate_id == "candidate_001"


# --- TEST K — baseline disabled ---
def test_k_baseline_disabled(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(spec, BASELINE_CANDIDATE_ID, 0, score=100.0),
        valid_eval(spec, "candidate_001", 1, score=95.0),
    ]
    result = _select(
        tmp_path,
        make_optimization_result(spec, evaluations),
        pol=policy(allow_baseline=False),
        spec=spec,
    )
    assert result.selected_candidate_id == "candidate_001"
    baseline_elig = next(
        e for e in result.eligibility_results if e.candidate_id == BASELINE_CANDIDATE_ID
    )
    assert baseline_elig.eligible is False
    assert "BASELINE_DISALLOWED" in baseline_elig.exclusion_reasons


# --- TEST L — provenance mismatch ---
def test_l_provenance_mismatch_excludes_or_errors(tmp_path: Path) -> None:
    spec = make_spec()
    other = make_spec(site_capacity_mw=50.0)
    evaluations = [valid_eval(spec, "candidate_001", 1)]
    # Fatal: provided spec does not match OptimizationResult.
    fatal = _select(
        tmp_path,
        make_optimization_result(spec, evaluations),
        spec=other,
    )
    assert fatal.status == "selection_error"

    # Per-candidate: hash mismatch excludes that candidate.
    evaluation = valid_eval(spec, "candidate_001", 1)
    good = valid_eval(spec, "candidate_002", 2, score=90.0)
    opt = make_optimization_result(spec, [evaluation, good])
    opt.candidate_hashes["candidate_001"] = "0" * 64
    result = _select(tmp_path, opt, spec=spec)
    assert result.status == "selected"
    assert result.selected_candidate_id == "candidate_002"
    excluded = next(
        e for e in result.eligibility_results if e.candidate_id == "candidate_001"
    )
    assert "PROVENANCE_MISMATCH" in excluded.exclusion_reasons


# --- TEST M — repeated run ---
def test_m_repeated_run_identical(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(spec, BASELINE_CANDIDATE_ID, 0, score=94.0, warnings=1),
        invalid_electrical_eval(spec, "candidate_001", 1, score=99.0),
        valid_eval(spec, "candidate_002", 2, score=100.0, warnings=0),
    ]
    opt = make_optimization_result(spec, evaluations)
    first = _select(tmp_path, opt, spec=spec)
    second = _select(tmp_path, opt, spec=spec)
    assert first.selected_candidate_id == second.selected_candidate_id == "candidate_002"
    assert first.policy_hash == second.policy_hash
    assert first.selection_reason == second.selection_reason


# --- TEST N — no LLM dependency ---
def test_n_no_llm_dependency(tmp_path: Path) -> None:
    import engine.selection.selector as selector_mod

    source = Path(selector_mod.__file__).read_text(encoding="utf-8")
    assert "build_judge_llm" not in source
    assert "build_analyzer_llm" not in source
    assert "OpenAI" not in source
    assert "qwen" not in source.lower()
    spec = make_spec()
    result = _select(
        tmp_path,
        make_optimization_result(spec, [valid_eval(spec, "candidate_001", 1)]),
        spec=spec,
    )
    assert result.status == "selected"


# --- TEST O — no candidate mutation ---
def test_o_no_candidate_mutation(tmp_path: Path) -> None:
    spec = make_spec()
    run_id = "mut-run"
    evaluations = [
        valid_eval(spec, "candidate_001", 1, score=100.0),
        valid_eval(spec, "candidate_002", 2, score=95.0),
    ]
    opt = make_optimization_result(spec, evaluations, run_id=run_id)
    hashes_before = dict(opt.candidate_hashes)
    paths = {}
    for evaluation in evaluations:
        path = (
            tmp_path
            / run_id
            / "candidates"
            / evaluation.candidate_id
            / "candidate.py"
        )
        path.parent.mkdir(parents=True)
        body = f"source for {evaluation.candidate_id}\n"
        # Align on-disk hash with evaluation hash for provenance.
        evaluation.candidate_hash = sha256_text(body)
        opt.candidate_hashes[evaluation.candidate_id] = evaluation.candidate_hash
        path.write_text(body, encoding="utf-8")
        paths[evaluation.candidate_id] = (
            path,
            sha256_text(body),
        )
    hashes_before = dict(opt.candidate_hashes)
    result = _select(tmp_path, opt, spec=spec)
    assert result.status == "selected"
    for candidate_id, (path, digest) in paths.items():
        assert sha256_text(path.read_text(encoding="utf-8")) == digest
        assert opt.candidate_hashes[candidate_id] == hashes_before[candidate_id]


# --- TEST P — no arbitrary minimum-energy preference ---
def test_p_energy_does_not_silently_win(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        valid_eval(
            spec,
            "candidate_001",
            1,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            energy=10.0,
            runtime=1.0,
        ),
        valid_eval(
            spec,
            "candidate_002",
            2,
            score=100.0,
            warnings=0,
            utilization=98.0,
            ramp=3.0,
            energy=90.0,
            runtime=1.0,
        ),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    # Tied on configured metrics → candidate_id order, not lower energy.
    assert result.selected_candidate_id == "candidate_001"
    energies = {
        r.candidate_id: r.total_energy_mwh for r in result.comparison_records
    }
    assert energies["candidate_001"] == 10.0
    assert energies["candidate_002"] == 90.0


# --- TEST Q — hard gate precedence ---
def test_q_hard_gate_precedence(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [
        make_evaluation(
            spec,
            candidate_id="candidate_001",
            iteration=1,
            electrical_passed=False,
            score=100.0,
            violations=[capacity_violation()],
            warnings=[],
            peak_capacity_utilization_percent=50.0,
            peak_ramp_mw_per_min=0.1,
            facility_energy_mwh=1.0,
            runtime_seconds=0.1,
            judge_verdict="acceptable",
        ),
        valid_eval(
            spec,
            "candidate_002",
            2,
            score=90.0,
            warnings=2,
            utilization=99.0,
            ramp=5.0,
            energy=80.0,
            runtime=5.0,
            judge_verdict="needs_improvement",
        ),
    ]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    assert result.selected_candidate_id == "candidate_002"
    assert not next(
        e for e in result.eligibility_results if e.candidate_id == "candidate_001"
    ).eligible


def test_persists_artifacts(tmp_path: Path) -> None:
    spec = make_spec()
    evaluations = [valid_eval(spec, "candidate_001", 1)]
    result = _select(tmp_path, make_optimization_result(spec, evaluations), spec=spec)
    reloaded = load_selection_result(str(tmp_path), result.run_id, result.selection_id)
    assert reloaded.selected_candidate_id == "candidate_001"
    assert reloaded.policy_hash == policy_hash(policy())
    directory = tmp_path / result.run_id / "selection" / result.selection_id
    assert (directory / "selection_result.json").is_file()
    assert (directory / "candidate_comparison.json").is_file()
    assert (directory / "selection_report.md").is_file()
    assert (directory / "history.jsonl").is_file()
