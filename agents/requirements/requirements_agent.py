"""Requirements Agent public API."""

from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

from shared.llm.factory import build_communicator_llm, build_requirements_llm
from agents.requirements.communicator import CommunicatorLLM, MockCommunicatorLLM, in_scope_text
from agents.requirements.llm import RequirementsLLM
from agents.requirements.policy import FIELD_LABELS, MAX_CLARIFICATION_QUESTIONS, REQUIRED_FOR_BASELINE
from agents.requirements.prompt_builder import build_communicator_prompt, build_requirements_prompt
from agents.requirements.providers import ExtractionFormatError
from agents.requirements.schema import (
    DataCenterSpec,
    ReadinessResult,
    RequirementsAgentResult,
    RequirementsExtraction,
    RequirementsState,
)
from agents.requirements.state import merge_extraction
from agents.requirements.storage import (
    EVENT_CLARIFICATION_REQUESTED,
    EVENT_COMMUNICATOR_REVIEW,
    EVENT_EXTRACTION_RESULT,
    EVENT_REQUIREMENTS_READY,
    EVENT_STATE_UPDATED,
    EVENT_USER_MESSAGE,
    EVENT_VALIDATION_RESULT,
    append_history,
    load_state,
    save_state,
    state_exists,
    utc_now,
)
from agents.requirements.validator import evaluate_readiness


class RequirementsAgent:
    def __init__(
        self,
        llm: RequirementsLLM | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        communicator: CommunicatorLLM | None = None,
        models_config_path: Path | str | None = None,
    ) -> None:
        if llm is None:
            self.llm = build_requirements_llm(models_config_path)
            # Same requirements role config as extraction.
            self.communicator = communicator or build_communicator_llm(models_config_path)
        else:
            # Injected extractor (typical offline tests): default communicator is
            # MockCommunicatorLLM → NO_QUESTIONS so checklist-ready stays green.
            self.llm = llm
            self.communicator = communicator or MockCommunicatorLLM()
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex

    def process(self, user_message: str) -> RequirementsAgentResult:
        state = self._load_or_create(user_message)
        turn_id = f"user_turn_{state.revision_number + 1}"
        state.latest_user_message = user_message
        if not state.original_user_request:
            state.original_user_request = user_message

        append_history(
            self.runs_dir,
            state.run_id,
            EVENT_USER_MESSAGE,
            {"message": user_message},
            state.revision_number,
        )

        pre_readiness = evaluate_readiness(state)
        prompt = build_requirements_prompt(
            DataCenterSpec,
            state,
            pre_readiness,
            user_message,
        )
        try:
            extraction = self.llm.extract_requirements(prompt)
        except ExtractionFormatError:
            correction = (
                "\n\n### FORMAT CORRECTION\nYour last extraction was not valid for the "
                "expected JSON object. Extract the same user message again, returning "
                "only a valid JSON object in the specified shape, without commentary."
            )
            try:
                extraction = self.llm.extract_requirements(prompt + correction)
            except ExtractionFormatError:
                return self._request_restatement(state, pre_readiness)
        append_history(
            self.runs_dir,
            state.run_id,
            EVENT_EXTRACTION_RESULT,
            extraction.model_dump(mode="json"),
            state.revision_number,
        )

        merged = merge_extraction(state, extraction, turn_id)
        state = merged.state
        readiness = evaluate_readiness(
            state,
            extra_invalid=merged.type_invalid,
            extra_warnings=merged.warnings,
        )
        questions = _combine_questions(state, readiness, extraction)

        now = utc_now()
        state = state.model_copy(
            update={
                "missing_fields": readiness.missing_fields,
                "invalid_fields": readiness.invalid_fields,
                "conflicting_fields": readiness.conflicting_fields,
                "warnings": readiness.warnings,
                "clarification_questions": questions,
                "ready_for_programming": False,
                "revision_number": state.revision_number + 1,
                "updated_at": now,
            }
        )

        # A previously confirmed number still passes the checklist when the
        # *new* amount is missing its unit. Resolve that turn before handoff.
        if not readiness.ready or questions:
            save_state(state, self.runs_dir)
            append_history(
                self.runs_dir,
                state.run_id,
                EVENT_STATE_UPDATED,
                {"changes": merged.changes, "field_sources": state.field_sources},
                state.revision_number,
            )
            append_history(
                self.runs_dir,
                state.run_id,
                EVENT_VALIDATION_RESULT,
                readiness.model_dump(mode="json"),
                state.revision_number,
            )
            append_history(
                self.runs_dir,
                state.run_id,
                EVENT_CLARIFICATION_REQUESTED,
                {"questions": questions},
                state.revision_number,
            )
            return RequirementsAgentResult(
                status="needs_clarification",
                state=state,
                questions=questions,
                spec=None,
            )

        # Checklist passed — communicator may still open ambiguity questions.
        comm_prompt = build_communicator_prompt(state.spec, state, user_message)
        review = self.communicator.review(comm_prompt)
        scoped_questions = in_scope_text(review.questions) if review.decision == "needs_clarification" else []
        review = review.model_copy(
            update={
                "decision": "needs_clarification" if scoped_questions else "no_questions",
                "questions": scoped_questions,
                "reasons": in_scope_text(review.reasons),
            }
        )
        append_history(
            self.runs_dir,
            state.run_id,
            EVENT_VALIDATION_RESULT,
            readiness.model_dump(mode="json"),
            state.revision_number,
        )
        append_history(
            self.runs_dir,
            state.run_id,
            EVENT_COMMUNICATOR_REVIEW,
            review.model_dump(mode="json"),
            state.revision_number,
        )

        if review.questions:
            capped = review.questions[:MAX_CLARIFICATION_QUESTIONS]
            state = state.model_copy(
                update={
                    "clarification_questions": capped,
                    "ready_for_programming": False,
                    "updated_at": utc_now(),
                }
            )
            save_state(state, self.runs_dir)
            append_history(
                self.runs_dir,
                state.run_id,
                EVENT_STATE_UPDATED,
                {"changes": merged.changes, "field_sources": state.field_sources},
                state.revision_number,
            )
            append_history(
                self.runs_dir,
                state.run_id,
                EVENT_CLARIFICATION_REQUESTED,
                {"questions": capped, "source": "communicator"},
                state.revision_number,
            )
            return RequirementsAgentResult(
                status="needs_clarification",
                state=state,
                questions=capped,
                spec=None,
            )

        state = state.model_copy(
            update={
                "clarification_questions": [],
                "ready_for_programming": True,
                "updated_at": utc_now(),
            }
        )
        save_state(state, self.runs_dir)
        append_history(
            self.runs_dir,
            state.run_id,
            EVENT_STATE_UPDATED,
            {"changes": merged.changes, "field_sources": state.field_sources},
            state.revision_number,
        )
        append_history(
            self.runs_dir,
            state.run_id,
            EVENT_REQUIREMENTS_READY,
            {"spec": state.spec.model_dump(mode="json")},
            state.revision_number,
        )
        return RequirementsAgentResult(
            status="ready_for_programming",
            state=state,
            questions=[],
            spec=state.spec,
        )

    def _request_restatement(
        self, state: RequirementsState, prior_readiness: ReadinessResult
    ) -> RequirementsAgentResult:
        questions = [
            "I couldn't extract the latest update. Could you restate the intended fields "
            "and values, including units for power and ramp rates? Prior values are unchanged."
        ]
        append_history(
            self.runs_dir, state.run_id, EVENT_EXTRACTION_RESULT,
            {"error": "invalid_extraction_format", "attempts": 2}, state.revision_number,
        )
        state = state.model_copy(
            update={
                "missing_fields": prior_readiness.missing_fields,
                "ready_for_programming": False,
                "clarification_questions": questions,
                "revision_number": state.revision_number + 1,
                "updated_at": utc_now(),
            }
        )
        save_state(state, self.runs_dir)
        append_history(
            self.runs_dir, state.run_id, EVENT_STATE_UPDATED,
            {"changes": {}, "field_sources": state.field_sources}, state.revision_number,
        )
        append_history(
            self.runs_dir, state.run_id, EVENT_CLARIFICATION_REQUESTED,
            {"questions": questions, "source": "extraction_format"}, state.revision_number,
        )
        return RequirementsAgentResult(status="needs_clarification", state=state, questions=questions)

    def _load_or_create(self, user_message: str) -> RequirementsState:
        if state_exists(self.runs_dir, self.run_id):
            return load_state(self.runs_dir, self.run_id)
        now = utc_now()
        return RequirementsState(
            run_id=self.run_id,
            original_user_request=user_message,
            latest_user_message=user_message,
            created_at=now,
            updated_at=now,
        )


def _combine_questions(
    state: RequirementsState,
    readiness: ReadinessResult,
    extraction: RequirementsExtraction,
) -> list[str]:
    questions = list(readiness.clarification_questions)
    if "workload_model" in readiness.invalid_fields:
        # A legacy model is still validated, but chat cannot edit it. Avoid
        # asking for a value that the next turn is deliberately unable to merge.
        questions = [
            "The saved structured workload description is invalid. Please correct or remove "
            "it in the source specification, or start a new run."
            if FIELD_LABELS["workload_model"] in question else question
            for question in questions
        ]
    confirmed_valid = {
        name
        for name in REQUIRED_FOR_BASELINE
        if getattr(state.spec, name) is not None
        and name not in readiness.invalid_fields
        and name not in readiness.conflicting_fields
    }
    unit_questions: list[str] = []
    for question in in_scope_text(extraction.clarification_questions):
        if question in questions:
            continue
        if _asks_for_confirmed(question, confirmed_valid):
            continue
        # If the user gave an amount, asking for its unit is more actionable
        # than burying it after the five standard missing-baseline questions.
        if re.search(r"\b(?:units?|per second|per minute|per hour)\b", question, re.IGNORECASE):
            unit_questions.append(question)
        else:
            questions.append(question)
    return list(dict.fromkeys(unit_questions + questions))[:MAX_CLARIFICATION_QUESTIONS]


def _asks_for_confirmed(question: str, confirmed_valid: set[str]) -> bool:
    # Suppress direct repeats, not questions *about* an already set field
    # ("Does PUE include cooling?", "Which unit did the capacity update use?").
    lowered = question.strip().lower().rstrip("?.")
    for field in confirmed_valid:
        label = FIELD_LABELS.get(field, field).lower()
        names = {label, label.partition(" (")[0], field}
        if any(re.fullmatch(
            rf"(?:(?:what(?: is| are)?|(?:please )?(?:provide|specify)) (?:the )?)?"
            rf"{re.escape(name)}(?: should (?:be used|we use))?", lowered,
        ) for name in names):
            return True
    return False
