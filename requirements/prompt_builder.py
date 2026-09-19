"""Build the full LLM context from schema, state, and readiness."""

from __future__ import annotations

from pathlib import Path

import yaml

from requirements.schema import DataCenterSpec, ReadinessResult, RequirementsState

_PROMPTS_PATH = Path(__file__).with_name("prompts.yaml")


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
    """Return the complete LLM context for one requirements turn."""
    prompts = templates or load_prompt_templates()
    confirmed = {
        name: value
        for name, value in current_state.spec.model_dump().items()
        if value is not None and name in current_state.field_sources
    }
    assumptions = [
        {
            "field": item.field,
            "proposed_value": item.proposed_value,
            "reason": item.reason,
            "status": item.status,
        }
        for item in current_state.assumptions
    ]
    sections = [
        prompts["system_instructions"].strip(),
        "### CANONICAL SCHEMA FIELDS",
        ", ".join(schema.model_fields.keys()),
        "### CURRENT CANONICAL SPECIFICATION",
        _dump(current_state.spec.model_dump()),
        "### KNOWN USER-CONFIRMED VALUES",
        _dump(confirmed) if confirmed else "(none)",
        "### PROPOSED ASSUMPTIONS",
        _dump(assumptions) if assumptions else "(none)",
        "### MISSING REQUIRED INFORMATION (incomplete)",
        _list(readiness_result.missing_fields),
        "### CURRENT VALIDATION ERRORS (inconsistent)",
        _list(readiness_result.invalid_fields),
        "### CURRENT CONFLICTS (inconsistent)",
        _list(readiness_result.conflicting_fields),
        "### AMBIGUITIES (ambiguous)",
        _list(current_state.ambiguities),
        "### LATEST USER MESSAGE",
        latest_user_message,
        "### EXPECTED STRUCTURED RESPONSE",
        prompts["expected_response"].strip(),
    ]
    return "\n\n".join(sections)


def _dump(value: object) -> str:
    return yaml.safe_dump(value, sort_keys=False).strip()


def _list(values: list[str]) -> str:
    if not values:
        return "(none)"
    return "\n".join(f"- {item}" for item in values)
