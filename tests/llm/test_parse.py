"""Offline JSON parse tests for LLM responses."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from shared.llm.parse import parse_json_object, parse_model
from agents.requirements.llm import parse_extraction_payload
from agents.requirements.schema import RequirementsExtraction


def test_parse_fenced_json() -> None:
    payload = parse_json_object('intro\n```json\n{"pue": 1.2}\n```\n')
    assert payload == {"pue": 1.2}


def test_parse_raw_json() -> None:
    payload = parse_json_object('{"number_of_servers": 10}')
    assert payload["number_of_servers"] == 10


def test_parse_any_fence() -> None:
    payload = parse_json_object('```\n{"workload_type": "training"}\n```')
    assert payload["workload_type"] == "training"


def test_requirements_ready_keys_are_stripped() -> None:
    extraction = parse_extraction_payload(
        '{"extracted_fields": {"pue": 1.2}, "ready": true, "ready_for_programming": true}'
    )
    assert extraction.extracted_fields["pue"] == 1.2
    dumped = extraction.model_dump()
    assert "ready" not in dumped
    assert "ready_for_programming" not in dumped


def test_invalid_json_raises() -> None:
    with pytest.raises(ValueError, match="JSON object"):
        parse_json_object("not json at all")


def test_parse_model_validates() -> None:
    model = parse_model('{"extracted_fields": {"pue": 1.15}}', RequirementsExtraction)
    assert model.extracted_fields["pue"] == 1.15


def test_parse_model_rejects_wrong_shape() -> None:
    with pytest.raises(ValidationError):
        parse_model('{"extracted_fields": "nope"}', RequirementsExtraction)
