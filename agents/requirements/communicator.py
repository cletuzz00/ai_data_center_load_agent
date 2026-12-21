"""Communicator LLM protocol, parser, and mock. Runs after checklist only."""

from __future__ import annotations

import re
from typing import Protocol

from shared.llm.parse import parse_json_object
from agents.requirements.schema import CommunicatorReview

_NO_QUESTIONS = re.compile(r"^\s*NO_QUESTIONS\s*$", re.IGNORECASE)

# Free-form LLM questions can still stray beyond the coarse workload type.
# Distinguish workload timing from simulation timing and electrical limits.
_SCHEDULE_DETAILS = re.compile(
    r"\b(?:jobs?|schedul\w*|(?:inter)?arriv(?:als?|es?|ing)|batch(?:es)?|burst(?:s|y)?|"
    r"poisson|queues?|concurrency|diurnal|daily cycles?|duty cycles?|"
    r"idle (?:floor|periods?|intervals?)|workload model|utili[sz]ation|gpu (?:shares?|occupancy)|"
    r"peak hours?|time of day|workload (?:mix|split|pattern|distribution)|"
    r"(?:mix|split|ratio|proportion|share) (?:of |between )?(?:training|inference)|"
    r"\d+(?:\s*/\s*\d+|\s*%)\s*(?:training|inference)|"
    r"(?:training|inference)[/ ](?:inference|training) (?:mix|split|ratio)|"
    r"(?:continuous(?:ly)?|periodic(?:ally)?) (?:or|workload))\b",
    re.IGNORECASE,
)
_ELECTRICAL_OR_BASELINE = re.compile(
    r"\b(?:power|watts?|[kmg]?w|capacity|electrical|ramp|pue|psu|efficiency|"
    r"cooling|auxiliary|overhead|voltage|ups|(?:number of|how many) nodes|gpus? per node|"
    r"workload type|timestep|time step|sampling (?:rate|interval)|"
    r"simulation (?:duration|length|period|horizon)|duration of the simulation)\b",
    re.IGNORECASE,
)


def scheduling_only(text: str) -> bool:
    """Keep mixed questions when they also raise an in-scope electrical issue."""
    words = text.replace("_", " ").replace("-", " ")
    # A restatement of the site's known MW must not turn a question purely
    # about arrivals into an apparent electrical ambiguity.
    words = re.sub(r"^You specified\b.*?\.\s+", "", words, flags=re.IGNORECASE)
    focus = re.sub(r"^(?:For|Given|With)\b[^?]+?,\s*", "", words, flags=re.IGNORECASE)
    if _SCHEDULE_DETAILS.search(focus):
        words = focus
    return bool(_SCHEDULE_DETAILS.search(words) and not _ELECTRICAL_OR_BASELINE.search(words))


def in_scope_text(items: list[str]) -> list[str]:
    return [text for text in items if text.strip() and not scheduling_only(text)]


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
