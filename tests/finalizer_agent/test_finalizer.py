"""Finalizer tests I–W + integration. Offline only. No LLM / no execution."""

from __future__ import annotations

import json
from pathlib import Path

from engine.finalization.finalizer import Finalizer
from engine.finalization.integrity import sha256_file, verify_manifest
from engine.finalization.manifest import load_manifest
from agents.pcoder.hashing import sha256_text
from engine.selection.selector import CandidateSelector
from agents.summarizer.agent import SummarizerAgent
from agents.summarizer.providers.mock import MockSummarizerLLM
from tests.selection_agent.helpers import capacity_violation
from tests.summarizer_agent.helpers import (
    make_optimization_result,
    make_selection_result,
    make_spec,
    materialize_evaluation,
)


def _finalizer(tmp_path: Path) -> Finalizer:
    return Finalizer(runs_dir=tmp_path)


def _selected_fixture(tmp_path: Path, *, run_id: str = "fin-run", score: float = 100.0):
    spec = make_spec()
    source = "# selected generator\nPEAK = 90\n"
    selected = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="candidate_002",
        iteration=2,
        source=source,
        run_id=run_id,
        score=score,
        peak_facility_power_mw=90.0,
    )
    opt = make_optimization_result(spec, [selected], run_id=run_id)
    selection = make_selection_result(spec, opt, selected_evaluation=selected)
    return spec, opt, selection, selected, source


def test_i_successful_finalization(tmp_path: Path) -> None:
    spec, opt, selection, selected, _ = _selected_fixture(tmp_path)
    summary = SummarizerAgent(
        llm=MockSummarizerLLM(),
        runs_dir=str(tmp_path),
        provider="mock",
        model_name="mock",
    ).summarize(spec, opt, selection)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, summary)
    assert result.status == "completed"
    final = Path(result.final_directory)
    for name in (
        "final_load_generator.py",
        "load_profile.csv",
        "specification.json",
        "metrics.json",
        "validation_report.json",
        "validation_report.md",
        "optimization_summary.json",
        "optimization_summary.md",
        "final_summary.json",
        "final_summary.md",
        "README.md",
        "manifest.json",
    ):
        assert (final / name).is_file(), name


def test_j_generator_hash_integrity(tmp_path: Path) -> None:
    spec, opt, selection, selected, source = _selected_fixture(tmp_path)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    final_gen = Path(result.final_directory) / "final_load_generator.py"
    assert sha256_file(final_gen) == selected.candidate_hash
    assert sha256_file(final_gen) == sha256_text(source)
    assert result.selected_candidate_hash == selected.candidate_hash


def test_k_profile_provenance(tmp_path: Path) -> None:
    spec, opt, selection, selected, _ = _selected_fixture(tmp_path)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    src = Path(selected.execution_result.load_profile_path)  # type: ignore[union-attr]
    dst = Path(result.final_directory) / "load_profile.csv"
    assert dst.read_bytes() == src.read_bytes()
    assert sha256_file(dst) == sha256_file(src)


def test_l_specification_preservation(tmp_path: Path) -> None:
    spec, opt, selection, _, _ = _selected_fixture(tmp_path)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    payload = json.loads(
        (Path(result.final_directory) / "specification.json").read_text(encoding="utf-8")
    )
    assert payload == spec.model_dump(mode="json")


def test_m_metrics_preservation(tmp_path: Path) -> None:
    spec, opt, selection, selected, _ = _selected_fixture(tmp_path)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    payload = json.loads(
        (Path(result.final_directory) / "metrics.json").read_text(encoding="utf-8")
    )
    electrical = selected.electrical_validation
    assert payload["validation_id"] == electrical.validation_id  # type: ignore[union-attr]
    assert payload["peak_total_power_mw"] == (
        electrical.metrics.peak_total_power_mw or electrical.metrics.peak_facility_power_mw  # type: ignore[union-attr]
    )


def test_n_upstream_immutability(tmp_path: Path) -> None:
    spec, opt, selection, selected, source = _selected_fixture(tmp_path)
    cand_path = tmp_path / "fin-run" / "candidates" / "candidate_002" / "candidate.py"
    profile = Path(selected.execution_result.load_profile_path)  # type: ignore[union-attr]
    before_cand = sha256_file(cand_path)
    before_profile = sha256_file(profile)
    _finalizer(tmp_path).finalize(spec, opt, selection, None)
    assert sha256_file(cand_path) == before_cand
    assert sha256_file(profile) == before_profile
    assert cand_path.read_text(encoding="utf-8") == source


def test_o_missing_candidate(tmp_path: Path) -> None:
    spec, opt, selection, selected, _ = _selected_fixture(tmp_path)
    cand_path = tmp_path / "fin-run" / "candidates" / "candidate_002" / "candidate.py"
    cand_path.unlink()
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    assert result.status == "finalization_failed"
    assert result.error_reason


def test_p_hash_mismatch(tmp_path: Path) -> None:
    spec, opt, selection, selected, _ = _selected_fixture(tmp_path)
    selection.selected_candidate_hash = "0" * 64
    selected.candidate_hash = "0" * 64
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    assert result.status == "finalization_failed"
    assert "hash mismatch" in (result.error_reason or "").lower()


def test_q_missing_load_profile(tmp_path: Path) -> None:
    spec, opt, selection, selected, _ = _selected_fixture(tmp_path)
    Path(selected.execution_result.load_profile_path).unlink()  # type: ignore[arg-type]
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    assert result.status == "finalization_failed"
    assert "load profile" in (result.error_reason or "").lower()


def test_r_summary_llm_failure_completed_with_warnings(tmp_path: Path) -> None:
    spec, opt, selection, selected, _ = _selected_fixture(tmp_path)
    summary = SummarizerAgent(
        llm=MockSummarizerLLM(fail=True),
        runs_dir=str(tmp_path),
        provider="mock",
        model_name="mock",
    ).summarize(spec, opt, selection)
    assert summary.status == "summary_failed"
    result = _finalizer(tmp_path).finalize(spec, opt, selection, summary)
    assert result.status == "completed_with_warnings"
    assert (Path(result.final_directory) / "final_load_generator.py").is_file()
    assert result.warnings
    final_summary = json.loads(
        (Path(result.final_directory) / "final_summary.json").read_text(encoding="utf-8")
    )
    assert final_summary["narrative_generated_by"] == "Finalizer.fallback_summary"


def test_s_no_valid_candidate_diagnostic(tmp_path: Path) -> None:
    spec = make_spec()
    failed = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="candidate_001",
        iteration=1,
        electrical_passed=False,
        score=40.0,
        violations=[capacity_violation()],
        run_id="fin-run",
    )
    opt = make_optimization_result(spec, [failed], run_id="fin-run")
    selection = make_selection_result(
        spec,
        opt,
        status="no_eligible_candidate",
        selection_reason="no eligible candidates",
    )
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    assert result.status == "no_valid_candidate"
    final = Path(result.final_directory)
    assert not (final / "final_load_generator.py").exists()
    assert not (final / "load_profile.csv").exists()
    assert (final / "specification.json").is_file()
    assert (final / "manifest.json").is_file()
    manifest = load_manifest(final / "manifest.json")
    assert manifest.selected_candidate_id is None
    assert manifest.engineering_validation_status == "failed"


def test_t_manifest_integrity(tmp_path: Path) -> None:
    spec, opt, selection, _, _ = _selected_fixture(tmp_path)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    manifest = load_manifest(result.manifest_path)
    errors = verify_manifest(Path(result.final_directory), manifest)
    assert errors == []


def test_u_repeated_finalization(tmp_path: Path) -> None:
    spec, opt, selection, selected, source = _selected_fixture(tmp_path)
    first = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    second = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    assert first.status in {"completed", "completed_with_warnings"}
    assert second.status in {"completed", "completed_with_warnings"}
    final_gen = Path(second.final_directory) / "final_load_generator.py"
    assert sha256_file(final_gen) == selected.candidate_hash
    assert final_gen.read_text(encoding="utf-8") == source
    assert not (tmp_path / "fin-run" / "final_tmp").exists()


def test_v_no_execution(tmp_path: Path, monkeypatch) -> None:
    spec, opt, selection, _, _ = _selected_fixture(tmp_path)
    calls: list[object] = []

    def _forbid(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Finalizer must not execute candidates")

    monkeypatch.setattr("subprocess.run", _forbid)
    monkeypatch.setattr("subprocess.Popen", _forbid)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    assert result.status in {"completed", "completed_with_warnings"}
    assert calls == []


def test_w_offline_no_llm(tmp_path: Path) -> None:
    spec, opt, selection, _, _ = _selected_fixture(tmp_path)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, summary_result=None)
    assert result.status == "completed_with_warnings"
    assert (Path(result.final_directory) / "final_summary.md").is_file()


def test_integration_selector_summarizer_finalizer(tmp_path: Path) -> None:
    spec = make_spec()
    run_id = "integ-run"
    baseline = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="baseline",
        iteration=0,
        source="# baseline\nX=72\n",
        run_id=run_id,
        electrical_passed=False,
        score=72.0,
        peak_facility_power_mw=120.0,
        violations=[capacity_violation()],
    )
    c1 = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="candidate_001",
        iteration=1,
        source="# c1\nX=91\n",
        run_id=run_id,
        electrical_passed=False,
        score=91.0,
        peak_facility_power_mw=110.0,
        violations=[capacity_violation()],
    )
    c2_source = "# c2 selected\nX=100\n"
    c2 = materialize_evaluation(
        tmp_path,
        spec,
        candidate_id="candidate_002",
        iteration=2,
        source=c2_source,
        run_id=run_id,
        electrical_passed=True,
        score=100.0,
        peak_facility_power_mw=96.2,
    )
    opt = make_optimization_result(spec, [baseline, c1, c2], run_id=run_id)
    selection = CandidateSelector(runs_dir=str(tmp_path), persist=True).select(opt, spec)
    assert selection.status == "selected"
    assert selection.selected_candidate_id == "candidate_002"

    summary = SummarizerAgent(
        llm=MockSummarizerLLM(),
        runs_dir=str(tmp_path),
        provider="mock",
        model_name="mock",
    ).summarize(spec, opt, selection)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, summary)
    assert result.status == "completed"
    final_gen = Path(result.final_directory) / "final_load_generator.py"
    assert sha256_file(final_gen) == c2.candidate_hash
    assert sha256_file(final_gen) == sha256_text(c2_source)
    final_profile = Path(result.final_directory) / "load_profile.csv"
    assert final_profile.read_bytes() == Path(
        c2.execution_result.load_profile_path  # type: ignore[arg-type]
    ).read_bytes()
    metrics = json.loads(
        (Path(result.final_directory) / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["execution_id"] == c2.execution_result.execution_id  # type: ignore[union-attr]
    assert metrics["validation_id"] == c2.electrical_validation.validation_id  # type: ignore[union-attr]


def test_integration_all_fail_no_generator(tmp_path: Path) -> None:
    spec = make_spec()
    run_id = "fail-run"
    evaluations = [
        materialize_evaluation(
            tmp_path,
            spec,
            candidate_id=cid,
            iteration=i,
            source=f"# {cid}\n",
            run_id=run_id,
            electrical_passed=False,
            score=float(70 + i),
            violations=[capacity_violation()],
        )
        for i, cid in enumerate(["baseline", "candidate_001", "candidate_002"])
    ]
    opt = make_optimization_result(spec, evaluations, run_id=run_id)
    selection = CandidateSelector(runs_dir=str(tmp_path), persist=True).select(opt, spec)
    assert selection.status == "no_eligible_candidate"
    summary = SummarizerAgent(
        llm=MockSummarizerLLM(),
        runs_dir=str(tmp_path),
        provider="mock",
        model_name="mock",
    ).summarize(spec, opt, selection)
    result = _finalizer(tmp_path).finalize(spec, opt, selection, summary)
    assert result.status == "no_valid_candidate"
    assert not (Path(result.final_directory) / "final_load_generator.py").exists()


def test_selection_error_fails(tmp_path: Path) -> None:
    spec = make_spec()
    selected = materialize_evaluation(
        tmp_path, spec, candidate_id="candidate_001", iteration=1, run_id="err-run"
    )
    opt = make_optimization_result(spec, [selected], run_id="err-run")
    selection = make_selection_result(
        spec,
        opt,
        status="selection_error",
        error_reason="broken selection",
        selection_reason="error",
    )
    result = _finalizer(tmp_path).finalize(spec, opt, selection, None)
    assert result.status == "finalization_failed"
    assert "broken selection" in (result.error_reason or "")
