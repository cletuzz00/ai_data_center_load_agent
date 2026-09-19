"""Prompt-builder section tests."""

from __future__ import annotations

from requirements.llm import parse_extraction_payload
from requirements.prompt_builder import build_requirements_prompt
from requirements.schema import DataCenterSpec, RequirementsState
from requirements.storage import utc_now
from requirements.validator import evaluate_readiness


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
        "Use 10,000 servers.",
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
        "Use 10,000 servers.",
        "site_capacity_mw",
    ):
        assert section in prompt
    assert "do NOT decide readiness" in prompt.lower() or "do not decide readiness" in prompt.lower()


def test_parse_extraction_drops_ready_flag() -> None:
    extraction = parse_extraction_payload(
        """```json
        {"extracted_fields": {"pue": 1.2}, "ready": true, "ready_for_programming": true}
        ```"""
    )
    assert extraction.extracted_fields == {"pue": 1.2}
    assert "ready" not in extraction.model_dump()
