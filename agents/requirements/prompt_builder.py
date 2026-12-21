"""Build the full LLM context from schema, state, and readiness."""

from __future__ import annotations

from pathlib import Path

import yaml

from agents.requirements.communicator import in_scope_text, scheduling_only
from agents.requirements.schema import DataCenterSpec, ReadinessResult, RequirementsState

_PROMPTS_PATH = Path(__file__).with_name("prompts.yaml")
_LEGACY_FIELDS = {"workload_model"}


def load_prompt_templates(path: Path | None = None) -> dict[str, str]:
    prompt_path = path or _PROMPTS_PATH
    raw = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid prompts file: {prompt_path}")
    return {str(key): str(value) for key, value in raw.items()}


def build_requirements_prompt(
    schema: type[DataCenterSpec],
    current_state: RequirementsState,
    readiness_result: ReadinessResult,
    latest_user_message: str,
    *,
    templates: dict[str, str] | None = None,
) -> str:
    """Return the complete LLM context for one requirements extraction turn."""
    prompts = templates or load_prompt_templates()
    assumptions = [
        {
            "field": item.field,
            "proposed_value": item.proposed_value,
            "reason": item.reason,
            "status": item.status,
        }
        for item in current_state.assumptions
        if item.field not in _LEGACY_FIELDS and not scheduling_only(item.reason)
    ]
    sections = [
        prompts["system_instructions"].strip(),
        "### CANONICAL SCHEMA FIELDS",
        ", ".join(name for name in schema.model_fields if name not in _LEGACY_FIELDS),
        "### CURRENT CANONICAL SPECIFICATION",
        _dump(current_state.spec.model_dump(mode="json", exclude=_LEGACY_FIELDS)),
        "### KNOWN USER-CONFIRMED VALUES",
        _confirmed(current_state),
        "### PROPOSED ASSUMPTIONS",
        _dump(assumptions) if assumptions else "(none)",
        "### MISSING REQUIRED INFORMATION (incomplete)",
        _list(readiness_result.missing_fields),
        "### CURRENT VALIDATION ERRORS (inconsistent)",
        _list(in_scope_text(readiness_result.invalid_fields)),
        "### CURRENT CONFLICTS (inconsistent)",
        _list(readiness_result.conflicting_fields),
        "### AMBIGUITIES (ambiguous)",
        _list(in_scope_text(current_state.ambiguities)),
        "### PREVIOUS CLARIFICATION QUESTIONS",
        _list(in_scope_text(current_state.clarification_questions)),
        "### LATEST USER MESSAGE",
        latest_user_message,
        "### EXPECTED STRUCTURED RESPONSE",
        prompts["expected_response"].strip(),
    ]
    return "\n\n".join(sections)


def build_communicator_prompt(
    spec: DataCenterSpec,
    current_state: RequirementsState,
    latest_user_message: str,
    *,
    templates: dict[str, str] | None = None,
) -> str:
    """Prompt for post-checklist HumanEvalComm-style clarification review."""
    prompts = templates or load_prompt_templates()
    sections = [
        prompts["communicator_instructions"].strip(),
        "### CHECKLIST STATUS",
        "Deterministic readiness checklist PASSED. All required fields are present and valid.",
        "### VALIDATED DATACENTERSPEC",
        _dump(spec.model_dump(mode="json", exclude=_LEGACY_FIELDS)),
        "### KNOWN USER-CONFIRMED VALUES",
        _confirmed(current_state),
        "### ORIGINAL USER REQUEST",
        current_state.original_user_request or "(none)",
        "### LATEST USER MESSAGE",
        latest_user_message,
        "### AMBIGUITIES NOTED EARLIER",
        _list(in_scope_text(current_state.ambiguities)),
        "### RESPONSE",
        "Return NO_QUESTIONS or JSON with decision/questions/reasons.",
    ]
    return "\n\n".join(sections)


def _confirmed(state: RequirementsState) -> str:
    values = state.spec.model_dump(
        mode="json", include=set(state.field_sources), exclude=_LEGACY_FIELDS, exclude_none=True
    )
    return _dump(values) if values else "(none)"


def _dump(value: object) -> str:
    return yaml.safe_dump(value, sort_keys=False).strip()


def _list(values: list[str]) -> str:
    if not values:
        return "(none)"
    return "\n".join(f"- {item}" for item in values)
