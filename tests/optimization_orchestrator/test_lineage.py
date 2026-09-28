"""Candidate lineage and provenance for both strategies."""

from __future__ import annotations

from pathlib import Path

from agents.pcoder.agent import PCoderAgent
from agents.pcoder.hashing import sha256_text
from agents.pcoder.providers.mock import MockPCoderLLM
from agents.programmer.providers.mock import BASELINE_SOURCE
from tests.optimization_orchestrator.helpers import (
    ScriptedValidator,
    SequencePCoderLLM,
    capacity_failure,
    config,
    generation,
    make_baseline,
    make_designer,
    make_harness,
    make_spec,
    variant_source,
)
from tests.pcoder_agent.helpers import make_analysis


def test_iterative_chain_records_each_parent(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM(
            [generation("L1"), generation("L2"), generation("L3")]
        ),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=3, strategy="iterative"),
    )
    assert result.generated_candidate_ids == [
        "candidate_001",
        "candidate_002",
        "candidate_003",
    ]
    assert result.lineage == {
        "candidate_001": "baseline",
        "candidate_002": "candidate_001",
        "candidate_003": "candidate_002",
    }
    # Each evaluated candidate carries the source produced for it.
    assert harness.executor.calls[1][1] == variant_source("L1")
    assert harness.executor.calls[2][1] == variant_source("L2")
    assert harness.executor.calls[3][1] == variant_source("L3")


def test_independent_fan_out_from_baseline(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM(
            [generation("I1"), generation("I2"), generation("I3")]
        ),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=3, strategy="independent"),
    )
    assert set(result.lineage.values()) == {"baseline"}
    assert [g.analysis_source_candidate_id for g in result.generations] == [
        "baseline",
        "candidate_001",
        "candidate_002",
    ]
    assert [g.code_source_candidate_id for g in result.generations] == [
        "baseline",
        "baseline",
        "baseline",
    ]


def test_candidate_hashes_are_recorded_per_candidate(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([generation("H1"), generation("H2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2),
    )
    assert result.candidate_hashes["baseline"] == sha256_text(BASELINE_SOURCE)
    assert result.candidate_hashes["candidate_001"] == sha256_text(variant_source("H1"))
    assert result.candidate_hashes["candidate_002"] == sha256_text(variant_source("H2"))
    assert len(set(result.candidate_hashes.values())) == 3


def test_evaluations_carry_both_provenance_sources(tmp_path: Path) -> None:
    spec = make_spec()
    harness = make_harness(
        tmp_path,
        validator=ScriptedValidator(default=capacity_failure()),
        pcoder_llm=SequencePCoderLLM([generation("P1"), generation("P2")]),
    )
    result = harness.orchestrator.run(
        spec,
        make_baseline(spec),
        make_designer(spec),
        config(max_iterations=2, strategy="independent"),
    )
    second = result.evaluations[2]
    assert second.candidate_id == "candidate_002"
    assert second.source_candidate_id == "baseline"
    assert second.analysis_source_candidate_id == "candidate_001"


def test_pcoder_accepts_split_code_and_analysis_provenance(tmp_path: Path) -> None:
    """Independent strategy: baseline code plus a later candidate's analysis."""
    spec = make_spec()
    analysis = make_analysis(spec, candidate_id="candidate_001")
    agent = PCoderAgent(
        llm=MockPCoderLLM(),
        runs_dir=str(tmp_path),
        run_id="split-run",
        provider="mock",
        model_name="mock-pcoder",
    )
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        source_strategy="baseline",
        programmer_generation_id="generation_001",
        analysis_source_candidate_id="candidate_001",
    )
    assert result.status == "generated"
    assert result.source_candidate_id == "baseline"
    assert result.source_strategy == "baseline"


def test_pcoder_rejects_unexpected_analysis_provenance(tmp_path: Path) -> None:
    spec = make_spec()
    analysis = make_analysis(spec, candidate_id="candidate_999")
    llm = MockPCoderLLM()
    agent = PCoderAgent(
        llm=llm,
        runs_dir=str(tmp_path),
        run_id="split-run-bad",
        provider="mock",
        model_name="mock-pcoder",
    )
    result = agent.generate_improved_code(
        spec,
        BASELINE_SOURCE,
        analysis,
        source_candidate_id="baseline",
        source_strategy="baseline",
        programmer_generation_id="generation_001",
        analysis_source_candidate_id="candidate_001",
    )
    assert result.status == "generation_failed"
    assert "provenance" in (result.error_reason or "").lower()
    assert llm.calls == 0
