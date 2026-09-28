"""Communicator LLM protocol, parser, and mock. Runs after checklist only."""

from __future__ import annotations

import re
from typing import Protocol

from shared.llm.parse import parse_json_object
from agents.requirements.schema import CommunicatorReview

_NO_QUESTIONS = re.compile(r"^\s*NO_QUESTIONS\s*$", re.IGNORECASE)


class CommunicatorLLM(Protocol):
    def review(self, prompt: str) -> CommunicatorReview:
        """Ask clarifying questions or return no_questions. Must not set readiness."""


def parse_communicator_payload(content: str) -> CommunicatorReview:
    """Parse JSON review or plain HumanEvalComm-style NO_QUESTIONS text.

    Drops any readiness keys. Empty question lists collapse to no_questions.
    """
    stripped = content.strip()
    if _NO_QUESTIONS.match(stripped):
        return CommunicatorReview(decision="no_questions", questions=[], reasons=[])

    payload = parse_json_object(content)
    payload.pop("ready", None)
    payload.pop("ready_for_programming", None)
    review = CommunicatorReview.model_validate(payload)
    if review.decision == "no_questions":
        return review.model_copy(update={"questions": []})
    questions = [q.strip() for q in review.questions if str(q).strip()]
    if not questions:
        return CommunicatorReview(
            decision="no_questions",
            questions=[],
            reasons=list(review.reasons),
        )
    return review.model_copy(update={"questions": questions})


class MockCommunicatorLLM:
    """Default offline communicator: always NO_QUESTIONS unless canned reviews."""

    def __init__(self, canned: list[CommunicatorReview] | None = None) -> None:
        self._canned = list(canned or [])

    def review(self, prompt: str) -> CommunicatorReview:
        if self._canned:
            return self._canned.pop(0)
        return CommunicatorReview(decision="no_questions", questions=[], reasons=[])
