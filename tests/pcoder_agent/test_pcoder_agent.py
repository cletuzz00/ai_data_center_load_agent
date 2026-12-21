"""PCoderAgent acceptance tests A–R. Mock LLM only. No network / no execution."""

from __future__ import annotations

import hashlib
from pathlib import Path

from agents.pcoder.agent import PCoderAgent
from agents.pcoder.diff import unified_diff
from agents.pcoder.hashing import sha256_text
from agents.pcoder.manager import CANDIDATE_FILENAME, DIFF_FILENAME, candidates_root
from agents.pcoder.providers.mock import (
    IMPROVED_SOURCE,
    MockPCoderLLM,
    malformed_generation,
    missing_entrypoint_generation,
    side_effect_generation,
    validator_tamper_generation,
)
from agents.programmer.fingerprint import spec_hash
from agents.programmer.providers.mock import BASELINE_SOURCE
from tests.pcoder_agent.helpers import (
    make_analysis,
    make_prohibited_analysis,
    make_spec,
    make_test_weakening_analysis,
)


def _agent(
    tmp_path: Path, llm: MockPCoderLLM | None = None, run_id: str = "pcoder-run"
) -> PCoderAgent:
    return PCoderAgent(
        llm=llm or MockPCoderLLM(),
        runs_dir=str(tmp_path),
        run_id=run_id,
        provider="mock",
        model_name="mock-pcoder",
    )


# --- TEST A — valid improvement ---
def test_a_valid_improvement(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generated"
    assert result.candidate_id == "candidate_001"
    assert result.candidate_hash == sha256_text(IMPROVED_SOURCE)
    assert result.output_file is not None
    assert Path(result.output_file).is_file()
    assert llm.calls == 1
    assert "IA001" in [c.action_id for c in result.changes]


# --- TEST B — no change needed ---
def test_b_no_change_skips_llm(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(
        spec, recommended_next_action="no_change_needed", candidate_state="valid"
    )
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "no_change_required"
    assert llm.calls == 0
    assert not (candidates_root(tmp_path, agent.run_id) / "candidate_001").exists()


def test_b2_no_change_still_generates_in_variant_mode(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(
        spec, recommended_next_action="no_change_needed", candidate_state="valid"
    )
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
        variant_mode=True,
    )
    assert result.status == "generated"
    assert llm.calls == 1
    assert "VARIANT MODE" in llm.prompts[0]


def test_b3_no_change_still_generates_with_force_mutation(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(
        spec, recommended_next_action="no_change_needed", candidate_state="valid"
    )
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
        force_mutation=True,
    )
    assert result.status == "generated"
    assert llm.calls == 1
    assert "FORCE MUTATION" in llm.prompts[0]


# --- TEST C — baseline immutability ---
def test_c_baseline_immutability(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    baseline_path = tmp_path / "programmer" / "baseline.py"
    baseline_path.parent.mkdir(parents=True)
    baseline_path.write_text(BASELINE_SOURCE, encoding="utf-8")
    before = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    agent = _agent(tmp_path)
    agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    after = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    assert before == after


# --- TEST D — invalid syntax ---
def test_d_invalid_syntax(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    llm = MockPCoderLLM(generation=malformed_generation())
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generation_failed"
    assert "syntax" in (result.error_reason or "").lower()
    assert not (candidates_root(tmp_path, agent.run_id) / "candidate_001").exists()


# --- TEST E — missing entrypoint ---
def test_e_missing_entrypoint(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    llm = MockPCoderLLM(generation=missing_entrypoint_generation())
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generation_failed"
    assert "entrypoint" in (result.error_reason or "").lower()


# --- TEST F — specification preservation ---
def test_f_spec_in_prompt_unchanged(tmp_path: Path) -> None:
    spec = make_spec(site_capacity_mw=123.0)
    analysis = make_analysis(spec)
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    digest_before = spec_hash(spec)
    agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert llm.calls == 1
    assert (
        '"site_capacity_mw": 123.0' in llm.prompts[0]
        or '"site_capacity_mw": 123' in llm.prompts[0]
    )
    assert spec_hash(spec) == digest_before
    assert spec.site_capacity_mw == 123.0


# --- TEST G — preservation constraints ---
def test_g_preservation_constraints(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    prompt = llm.prompts[0]
    assert "preserve GPU power equation" in prompt
    assert "preserve PUE" in prompt or "preserve node aggregation" in prompt
    assert any("GPU" in c or "gpu" in c.lower() for c in result.preserved_constraints)


# --- TEST H — provenance mismatch ---
def test_h_provenance_mismatch(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec, candidate_id="candidate_999")
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generation_failed"
    assert "provenance" in (result.error_reason or "").lower()
    assert llm.calls == 0


# --- TEST I — provider independence / no network ---
def test_i_mock_no_network(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    agent = _agent(tmp_path, MockPCoderLLM())
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generated"
    assert result.model_provider == "mock"


# --- TEST J — deterministic hashing ---
def test_j_deterministic_hash() -> None:
    a = sha256_text(IMPROVED_SOURCE)
    b = sha256_text(IMPROVED_SOURCE)
    assert a == b
    assert a != sha256_text(BASELINE_SOURCE)


# --- TEST K — sequential candidate IDs ---
def test_k_sequential_candidate_ids(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    agent = _agent(tmp_path, MockPCoderLLM(), run_id="seq")
    ids = []
    for _ in range(3):
        result = agent.generate_improved_code(
            spec,
            BASELINE_SOURCE,
            analysis,
            source_candidate_id="baseline",
            programmer_generation_id="generation_001",
        )
        assert result.status == "generated"
        ids.append(result.candidate_id)
    assert ids == ["candidate_001", "candidate_002", "candidate_003"]
    root = candidates_root(tmp_path, "seq")
    assert (root / "candidate_001" / CANDIDATE_FILENAME).is_file()
    assert (root / "candidate_002" / CANDIDATE_FILENAME).is_file()
    assert (root / "candidate_003" / CANDIDATE_FILENAME).is_file()


# --- TEST L — independent lineage from baseline ---
def test_l_independent_lineage(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    agent = _agent(tmp_path, MockPCoderLLM(), run_id="indep")
    r1 = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        source_strategy="baseline",
        programmer_generation_id="generation_001",
    )
    r2 = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        source_strategy="baseline",
        programmer_generation_id="generation_001",
    )
    assert r1.source_candidate_id == "baseline"
    assert r2.source_candidate_id == "baseline"
    assert r1.source_strategy == "baseline"
    assert r2.source_strategy == "baseline"


# --- TEST M — chained lineage ---
def test_m_chained_lineage(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    agent = _agent(tmp_path, MockPCoderLLM(), run_id="chain")
    r1 = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert r1.status == "generated"
    analysis2 = make_analysis(spec, candidate_id="candidate_001")
    r2 = agent.generate_improved_code(
        spec,
        IMPROVED_SOURCE,
        analysis2,
        source_candidate_id="candidate_001",
        source_strategy="previous_candidate",
    )
    assert r2.status == "generated"
    assert r2.candidate_id == "candidate_002"
    assert r2.source_candidate_id == "candidate_001"
    assert r2.source_strategy == "previous_candidate"


# --- TEST N — diff artifact ---
def test_n_diff_artifact(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    agent = _agent(tmp_path, MockPCoderLLM())
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.diff_path is not None
    diff_text = Path(result.diff_path).read_text(encoding="utf-8")
    expected = unified_diff(
        BASELINE_SOURCE,
        IMPROVED_SOURCE,
        from_name="baseline",
        to_name=result.candidate_id,
    )
    assert diff_text == expected
    assert DIFF_FILENAME in result.diff_path


# --- TEST O — no execution / import ---
def test_o_no_execution(tmp_path: Path) -> None:
    side_effect = Path("/tmp/pcoder_side_effect_should_not_exist")
    if side_effect.exists():
        side_effect.unlink()
    spec = make_spec()
    analysis = make_analysis(spec)
    llm = MockPCoderLLM(generation=side_effect_generation())
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generated"
    assert not side_effect.exists()


# --- TEST P — prohibited validator modification ---
def test_p_prohibited_validator_action(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_prohibited_analysis(spec)
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generation_failed"
    assert llm.calls == 0
    assert "prohibited" in (result.error_reason or "").lower()


# --- TEST Q — test weakening ---
def test_q_test_weakening(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_test_weakening_analysis(spec)
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generation_failed"
    assert llm.calls == 0


# --- TEST R — source candidate unchanged ---
def test_r_source_unchanged(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    source = BASELINE_SOURCE
    before = sha256_text(source)
    agent = _agent(tmp_path, MockPCoderLLM())
    agent.generate_improved_code(
        spec,
        source,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert sha256_text(source) == before


def test_static_reject_validator_tamper_in_source(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    llm = MockPCoderLLM(generation=validator_tamper_generation())
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        programmer_generation_id="generation_001",
    )
    assert result.status == "generation_failed"
    assert "prohibited" in (result.error_reason or "").lower()


def test_hash_mismatch_fails(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    llm = MockPCoderLLM()
    agent = _agent(tmp_path, llm)
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        source_candidate_hash="0" * 64,
        programmer_generation_id="generation_001",
    )
    assert result.status == "generation_failed"
    assert llm.calls == 0
