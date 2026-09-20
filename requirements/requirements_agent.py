"""Requirements Agent public API."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from llm.factory import build_requirements_llm
from requirements.llm import RequirementsLLM
from requirements.policy import FIELD_LABELS, MAX_CLARIFICATION_QUESTIONS, REQUIRED_FOR_BASELINE
from requirements.prompt_builder import build_requirements_prompt
from requirements.schema import (
    DataCenterSpec,
    ReadinessResult,
    RequirementsAgentResult,
    RequirementsExtraction,
    RequirementsState,
)
from requirements.state import merge_extraction
from requirements.storage import (
    EVENT_CLARIFICATION_REQUESTED,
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
from requirements.validator import evaluate_readiness


class RequirementsAgent:
    def __init__(
        self,
        llm: RequirementsLLM | None = None,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        models_config_path: Path | str | None = None,
    ) -> None:
        self.llm = llm or build_requirements_llm(models_config_path)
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
        extraction = self.llm.extract_requirements(prompt)
        append_history(
            self.runs_dir,
            state.run_id,
            EVENT_EXTRACTION_RESULT,
            extraction.model_dump(),
            state.revision_number,
        )

        merged = merge_extraction(state, extraction, turn_id)
        state = merged.state
        readiness = evaluate_readiness(
            state,
            extra_invalid=merged.type_invalid,
            extra_warnings=merged.warnings,
            ambiguities=extraction.ambiguities,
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
                "ready_for_programming": readiness.ready,
                "revision_number": state.revision_number + 1,
                "updated_at": now,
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
            EVENT_VALIDATION_RESULT,
            readiness.model_dump(),
            state.revision_number,
        )
        if readiness.ready:
            append_history(
                self.runs_dir,
                state.run_id,
                EVENT_REQUIREMENTS_READY,
                {"spec": state.spec.model_dump()},
                state.revision_number,
            )
            return RequirementsAgentResult(
                status="ready_for_programming",
                state=state,
                questions=[],
                spec=state.spec,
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
    confirmed_valid = {
        name
        for name in REQUIRED_FOR_BASELINE
        if getattr(state.spec, name) is not None
        and name not in readiness.invalid_fields
        and name not in readiness.conflicting_fields
    }
    for question in extraction.clarification_questions:
        if len(questions) >= MAX_CLARIFICATION_QUESTIONS:
            break
        if question in questions:
            continue
        if _asks_for_confirmed(question, confirmed_valid):
            continue
        questions.append(question)
    return questions[:MAX_CLARIFICATION_QUESTIONS]


def _asks_for_confirmed(question: str, confirmed_valid: set[str]) -> bool:
    lowered = question.lower()
    for field in confirmed_valid:
        label = FIELD_LABELS.get(field, field).lower()
        if label and label in lowered:
            return True
    return False
