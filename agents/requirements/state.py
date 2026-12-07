"""Deterministic merge of LLM extractions into RequirementsState."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from agents.requirements.communicator import in_scope_text, scheduling_only
from agents.requirements.schema import (
    SPEC_FIELD_NAMES,
    SPEC_FLOAT_FIELDS,
    SPEC_INT_FIELDS,
    SPEC_STR_FIELDS,
    WORKLOAD_TYPES,
    Assumption,
    DataCenterSpec,
    RequirementsExtraction,
    RequirementsState,
    WorkloadModel,
)


@dataclass
class MergeResult:
    state: RequirementsState
    changes: dict[str, dict[str, Any]] = field(default_factory=dict)
    type_invalid: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def merge_extraction(
    state: RequirementsState,
    extraction: RequirementsExtraction,
    turn_id: str,
) -> MergeResult:
    """Merge user-extracted values into the existing spec without resetting it."""
    spec_data = state.spec.model_dump()
    sources = dict(state.field_sources)
    changes: dict[str, dict[str, Any]] = {}
    type_invalid: list[str] = []
    warnings: list[str] = []

    for raw_name, raw_value in extraction.extracted_fields.items():
        name = str(raw_name)
        # A null is absence of evidence, not a correction or an invalid value.
        # Structured workload models may already exist in persisted/programmatic
        # specs; conversational updates must neither create nor overwrite them.
        if raw_value is None or name in {"ready", "ready_for_programming", "workload_model"}:
            continue
        if name not in SPEC_FIELD_NAMES:
            if not scheduling_only(name):
                warnings.append(f"ignored unknown extracted field '{name}'")
            continue
        try:
            coerced = coerce_spec_value(name, raw_value)
            # Validate this update on its own: a bad optional fraction should
            # request clarification, not invalidate the entire accumulated spec.
            DataCenterSpec.model_validate({name: coerced})
        except (TypeError, ValueError):
            type_invalid.append(name)
            continue
        previous = spec_data[name]
        spec_data[name] = coerced
        sources[name] = turn_id
        if previous != coerced:
            changes[name] = {"old": previous, "new": coerced}

    assumptions = list(state.assumptions)
    for item in in_scope_text(extraction.proposed_assumptions):
        assumptions.append(
            Assumption(
                field="unspecified",
                proposed_value=None,
                reason=item,
                status="proposed",
            )
        )

    for note in in_scope_text(extraction.possible_conflicts):
        warnings.append(f"possible conflict noted: {note}")

    updated = state.model_copy(
        update={
            "spec": DataCenterSpec.model_validate(spec_data),
            "field_sources": sources,
            "assumptions": assumptions,
            "ambiguities": in_scope_text(extraction.ambiguities),
        }
    )
    return MergeResult(
        state=updated,
        changes=changes,
        type_invalid=type_invalid,
        warnings=warnings,
    )


def coerce_spec_value(name: str, value: Any) -> Any:
    """Coerce an extracted value to the spec field type. Raises on failure."""
    from agents.requirements.units import QUANTITY_FIELDS, normalize_power_quantity

    if value is None:
        raise ValueError("null values are not merged")
    if name in QUANTITY_FIELDS:
        return normalize_power_quantity(name, value)
    if name == "workload_type":
        text = str(value).strip().lower()
        if text not in WORKLOAD_TYPES:
            raise ValueError(f"invalid workload_type: {value}")
        return text
    if name == "workload_model":
        if isinstance(value, WorkloadModel):
            return value
        if isinstance(value, dict):
            return WorkloadModel.model_validate(value)
        raise TypeError(f"cannot coerce {value!r} to WorkloadModel")
    if name in SPEC_STR_FIELDS:
        text = str(value).strip()
        if not text:
            raise ValueError("empty string")
        return text
    if name in SPEC_INT_FIELDS:
        if isinstance(value, bool):
            raise TypeError("boolean is not an int field")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            cleaned = value.replace(",", "").strip()
            return int(cleaned)
        raise TypeError(f"cannot coerce {value!r} to int")
    if name in SPEC_FLOAT_FIELDS:
        if isinstance(value, bool):
            raise TypeError("boolean is not a float field")
        if not isinstance(value, (int, float, str)):
            raise TypeError(f"cannot coerce {value!r} to float")
        number = float(value.replace(",", "") if isinstance(value, str) else value)
        if not isfinite(number):
            raise ValueError(f"{name} must be finite")
        return number
    raise ValueError(f"unsupported field: {name}")
