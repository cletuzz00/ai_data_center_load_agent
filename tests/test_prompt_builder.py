"""Prompt-builder section tests."""

from __future__ import annotations

from agents.requirements.llm import parse_extraction_payload
from agents.requirements.prompt_builder import build_communicator_prompt, build_requirements_prompt
from agents.requirements.schema import DataCenterSpec, RequirementsState
from agents.requirements.storage import utc_now
from agents.requirements.validator import evaluate_readiness


def test_prompt_contains_required_sections() -> None:
    now = utc_now()
    state = RequirementsState(
        run_id="prompt-test",
        spec=DataCenterSpec(site_capacity_mw=100),
        field_sources={"site_capacity_mw": "user_turn_1"},
        created_at=now,
        updated_at=now,
    )
    readiness = evaluate_readiness(state)
    prompt = build_requirements_prompt(
        DataCenterSpec,
        state,
        readiness,
        "Use 10,000 nodes.",
    )
    for section in (
        "### CURRENT CANONICAL SPECIFICATION",
        "### KNOWN USER-CONFIRMED VALUES",
        "### PROPOSED ASSUMPTIONS",
        "### MISSING REQUIRED INFORMATION (incomplete)",
        "### CURRENT VALIDATION ERRORS (inconsistent)",
        "### CURRENT CONFLICTS (inconsistent)",
        "### AMBIGUITIES (ambiguous)",
        "### LATEST USER MESSAGE",
        "### EXPECTED STRUCTURED RESPONSE",
        "Use 10,000 nodes.",
        "site_capacity_mw",
    ):
        assert section in prompt
    assert "do NOT decide readiness" in prompt.lower() or "do not decide readiness" in prompt.lower()
    assert "original numeric quantity and explicit SI unit" in prompt
    assert "Do not convert quantities" in prompt
    assert "bare quantity in ambiguous free text" in prompt
    assert "workload_model" not in prompt


def test_parse_extraction_drops_ready_flag() -> None:
    extraction = parse_extraction_payload(
        """```json
        {"extracted_fields": {"pue": 1.2}, "ready": true, "ready_for_programming": true}
        ```"""
    )
    assert extraction.extracted_fields == {"pue": 1.2}
    assert "ready" not in extraction.model_dump()


def test_communicator_prompt_contains_sections() -> None:
    now = utc_now()
    state = RequirementsState(
        run_id="comm-prompt",
        original_user_request="Build a 100 MW training load model.",
        spec=DataCenterSpec(
            site_capacity_mw=100,
            number_of_nodes=10_000,
            gpus_per_node=8,
            gpu_idle_w=100,
            gpu_max_w=700,
            psu_efficiency=0.94,
            pue=1.3,
            power_factor=0.95,
            workload_type="training",
            duration_hours=1,
            timestep_seconds=1,
        ),
        field_sources={"site_capacity_mw": "user_turn_1"},
        created_at=now,
        updated_at=now,
    )
    prompt = build_communicator_prompt(state.spec, state, "Confirm mixed vs training.")
    for section in (
        "### CHECKLIST STATUS",
        "### VALIDATED DATACENTERSPEC",
        "### KNOWN USER-CONFIRMED VALUES",
        "### ORIGINAL USER REQUEST",
        "### LATEST USER MESSAGE",
        "### AMBIGUITIES NOTED EARLIER",
        "Confirm mixed vs training.",
        "NO_QUESTIONS",
    ):
        assert section in prompt
    assert "communicator" in prompt.lower() or "clarifying" in prompt.lower()
