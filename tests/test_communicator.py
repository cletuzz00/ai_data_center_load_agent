"""Communicator parser and mock unit tests."""

from __future__ import annotations

import pytest

from agents.requirements.communicator import MockCommunicatorLLM, in_scope_text, parse_communicator_payload
from agents.requirements.schema import CommunicatorReview


def test_parse_plain_no_questions() -> None:
    review = parse_communicator_payload("NO_QUESTIONS")
    assert review.decision == "no_questions"
    assert review.questions == []


def test_parse_no_questions_case_insensitive() -> None:
    review = parse_communicator_payload("  no_questions  ")
    assert review.decision == "no_questions"


def test_parse_json_needs_clarification() -> None:
    review = parse_communicator_payload(
        """```json
        {
          "decision": "needs_clarification",
          "questions": ["Is mixed workload 50/50 training and inference?"],
          "reasons": ["ambiguous: mixed not defined"],
          "ready": true,
          "ready_for_programming": true
        }
        ```"""
    )
    assert review.decision == "needs_clarification"
    assert review.questions == ["Is mixed workload 50/50 training and inference?"]
    assert "ready" not in review.model_dump()
    assert "ready_for_programming" not in review.model_dump()


def test_parse_json_no_questions_clears_list() -> None:
    review = parse_communicator_payload(
        '{"decision": "no_questions", "questions": ["should be dropped"]}'
    )
    assert review.decision == "no_questions"
    assert review.questions == []


def test_parse_needs_clarification_without_questions_collapses() -> None:
    review = parse_communicator_payload(
        '{"decision": "needs_clarification", "questions": []}'
    )
    assert review.decision == "no_questions"


def test_mock_defaults_to_no_questions() -> None:
    mock = MockCommunicatorLLM()
    review = mock.review("any prompt")
    assert review.decision == "no_questions"
    assert review.questions == []


def test_mock_canned_reviews() -> None:
    canned = CommunicatorReview(
        decision="needs_clarification",
        questions=["What share is training?"],
        reasons=["ambiguous"],
    )
    mock = MockCommunicatorLLM(canned=[canned])
    assert mock.review("x").questions == ["What share is training?"]
    assert mock.review("y").decision == "no_questions"


def test_parse_invalid_raises() -> None:
    with pytest.raises(Exception):
        parse_communicator_payload("not json and not NO_QUESTIONS")


def test_scheduling_only_filter_preserves_electrical_and_simulation_questions() -> None:
    keep = [
        "Does the power cap during batch jobs apply to IT or facility draw?",
        "Which simulation duration should encompass these jobs?",
        "For batch inference, how many nodes should be modeled?",
        "Does 'idle' describe the GPUs or the whole facility?",
    ]
    discard = [
        "You specified a 4 MW site. What job arrival rate should be used?",
        "For the 4 MW site, what GPU utilization schedule should be assumed?",
        "What is the peak hour of the daily cycle?",
        "What is the ratio of training to inference?",
    ]
    assert in_scope_text(discard + keep) == keep
