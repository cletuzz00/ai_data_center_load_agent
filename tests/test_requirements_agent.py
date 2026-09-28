"""Requirements Agent scenario tests A-H. No network."""

from __future__ import annotations

from pathlib import Path

from agents.requirements.communicator import MockCommunicatorLLM
from agents.requirements.llm import MockRequirementsLLM, parse_extraction_payload
from agents.requirements.requirements_agent import RequirementsAgent
from agents.requirements.schema import CommunicatorReview, RequirementsExtraction
from agents.requirements.storage import load_state, read_history
from agents.requirements.validator import evaluate_readiness

INCOMPLETE_100MW = "Generate an electrical load profile for a 100 MW AI data center."
SERVERS_AND_GPUS = "Use 10,000 servers and 8 GPUs per server."
FULL_BASELINE = (
    "Generate a load model for a 100 MW AI data center. "
    "Use 10,000 servers and 8 GPUs per server. "
    "GPU idle power 100 W and max power 700 W. "
    "PSU efficiency 0.94. PUE 1.3. Power factor 0.95. "
    "Workload type training. Duration 1 hour. Timestep 1 second."
)


def _agent(tmp_path: Path, run_id: str = "run-test") -> RequirementsAgent:
    return RequirementsAgent(
        llm=MockRequirementsLLM(),
        runs_dir=str(tmp_path),
        run_id=run_id,
    )


def test_a_incomplete_initial_request(tmp_path: Path) -> None:
    result = _agent(tmp_path).process(INCOMPLETE_100MW)
    assert result.state.spec.site_capacity_mw == 100
    assert result.state.ready_for_programming is False
    assert result.status == "needs_clarification"
    assert result.state.missing_fields
    assert result.questions
    assert result.spec is None


def test_b_progressive_completion_preserves_capacity(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    first = agent.process("Generate a load model for a 100 MW AI data center.")
    second = agent.process(SERVERS_AND_GPUS)
    assert first.state.spec.site_capacity_mw == 100
    assert second.state.spec.site_capacity_mw == 100
    assert second.state.spec.number_of_servers == 10_000
    assert second.state.spec.gpus_per_server == 8
    assert second.status == "needs_clarification"


def test_c_invalid_pue(tmp_path: Path) -> None:
    result = _agent(tmp_path).process("PUE is 0.8.")
    assert result.state.ready_for_programming is False
    assert "pue" in result.state.invalid_fields or "pue" in result.state.conflicting_fields


def test_d_invalid_power_factor(tmp_path: Path) -> None:
    result = _agent(tmp_path).process("Power factor is 1.2.")
    assert result.status == "needs_clarification"
    assert "power_factor" in result.state.invalid_fields


def test_e_explicit_pue_update_is_recorded(tmp_path: Path) -> None:
    agent = _agent(tmp_path, run_id="pue-change")
    first = agent.process("PUE is 1.2.")
    second = agent.process("Change PUE to 1.15.")
    assert first.state.spec.pue == 1.2
    assert second.state.spec.pue == 1.15
    history = read_history(tmp_path, "pue-change")
    updates = [event for event in history if event["event"] == "STATE_UPDATED"]
    assert any(
        event["payload"].get("changes", {}).get("pue", {}).get("new") == 1.15
        for event in updates
    )


def test_f_all_baseline_fields_ready(tmp_path: Path) -> None:
    result = _agent(tmp_path).process(FULL_BASELINE)
    assert result.state.ready_for_programming is True
    assert result.status == "ready_for_programming"
    assert result.spec is not None
    assert result.spec.site_capacity_mw == 100
    assert result.spec.number_of_servers == 10_000
    assert result.spec.gpus_per_server == 8
    assert result.spec.gpu_idle_w == 100
    assert result.spec.gpu_max_w == 700
    assert result.spec.pue == 1.3
    assert result.spec.power_factor == 0.95
    assert result.spec.workload_type == "training"
    assert result.spec.duration_hours == 1
    assert result.spec.timestep_seconds == 1


def test_g_persistence_round_trip(tmp_path: Path) -> None:
    agent = _agent(tmp_path, run_id="persist")
    result = agent.process(INCOMPLETE_100MW)
    loaded = load_state(tmp_path, "persist")
    assert loaded == result.state


def test_h_resume_from_json_without_transcript(tmp_path: Path) -> None:
    first_agent = _agent(tmp_path, run_id="resume")
    first_agent.process(INCOMPLETE_100MW)
    resumed = RequirementsAgent(
        llm=MockRequirementsLLM(),
        runs_dir=str(tmp_path),
        run_id="resume",
    )
    second = resumed.process(SERVERS_AND_GPUS)
    assert second.state.spec.site_capacity_mw == 100
    assert second.state.spec.number_of_servers == 10_000
    assert second.state.spec.gpus_per_server == 8
    assert second.state.original_user_request == INCOMPLETE_100MW


def test_llm_cannot_bypass_readiness_gate() -> None:
    extraction = parse_extraction_payload(
        '{"extracted_fields": {"site_capacity_mw": 100}, "ready": true}'
    )
    assert extraction.extracted_fields == {"site_capacity_mw": 100}
    from agents.requirements.schema import DataCenterSpec, RequirementsState
    from agents.requirements.storage import utc_now

    now = utc_now()
    state = RequirementsState(
        run_id="bypass",
        spec=DataCenterSpec(site_capacity_mw=100),
        created_at=now,
        updated_at=now,
    )
    readiness = evaluate_readiness(state)
    assert readiness.ready is False
    assert readiness.missing_fields


def test_canned_extraction_is_used_when_provided(tmp_path: Path) -> None:
    canned = RequirementsExtraction(extracted_fields={"site_capacity_mw": 50})
    agent = RequirementsAgent(
        llm=MockRequirementsLLM(canned=[canned]),
        runs_dir=str(tmp_path),
        run_id="canned",
    )
    result = agent.process("ignore this text")
    assert result.state.spec.site_capacity_mw == 50


def test_communicator_questions_block_ready(tmp_path: Path) -> None:
    review = CommunicatorReview(
        decision="needs_clarification",
        questions=["Is 'training' continuous or with batch idle periods?"],
        reasons=["ambiguous: training schedule"],
    )
    agent = RequirementsAgent(
        llm=MockRequirementsLLM(),
        communicator=MockCommunicatorLLM(canned=[review]),
        runs_dir=str(tmp_path),
        run_id="comm-block",
    )
    result = agent.process(FULL_BASELINE)
    assert result.status == "needs_clarification"
    assert result.state.ready_for_programming is False
    assert result.spec is None
    assert "training" in result.questions[0].lower()
    history = read_history(tmp_path, "comm-block")
    assert any(event["event"] == "COMMUNICATOR_REVIEW" for event in history)
    assert not any(event["event"] == "REQUIREMENTS_READY" for event in history)


def test_communicator_no_questions_allows_ready(tmp_path: Path) -> None:
    agent = RequirementsAgent(
        llm=MockRequirementsLLM(),
        communicator=MockCommunicatorLLM(),
        runs_dir=str(tmp_path),
        run_id="comm-ok",
    )
    result = agent.process(FULL_BASELINE)
    assert result.status == "ready_for_programming"
    assert result.state.ready_for_programming is True
    history = read_history(tmp_path, "comm-ok")
    assert any(event["event"] == "COMMUNICATOR_REVIEW" for event in history)
    assert any(event["event"] == "REQUIREMENTS_READY" for event in history)


def test_communicator_skipped_when_checklist_fails(tmp_path: Path) -> None:
    review = CommunicatorReview(
        decision="needs_clarification",
        questions=["Should never be asked"],
        reasons=["test"],
    )
    agent = RequirementsAgent(
        llm=MockRequirementsLLM(),
        communicator=MockCommunicatorLLM(canned=[review]),
        runs_dir=str(tmp_path),
        run_id="comm-skip",
    )
    result = agent.process(INCOMPLETE_100MW)
    assert result.status == "needs_clarification"
    history = read_history(tmp_path, "comm-skip")
    assert not any(event["event"] == "COMMUNICATOR_REVIEW" for event in history)
    # Canned review unused — still available on next ready pass.
    assert agent.communicator.review("x").questions == ["Should never be asked"]
