"""Deterministic requirements validation and readiness gate."""

from __future__ import annotations

from agents.requirements.policy import (
    FIELD_LABELS,
    MAX_CLARIFICATION_QUESTIONS,
    QUESTION_GROUPS,
    QUESTION_PRIORITY,
    REQUIRED_FOR_BASELINE,
)
from agents.requirements.schema import DataCenterSpec, ReadinessResult, RequirementsState
from agents.requirements.units import QUANTITY_FIELDS, RAMP_FIELD


def evaluate_readiness(
    state: RequirementsState,
    *,
    extra_invalid: list[str] | None = None,
    extra_warnings: list[str] | None = None,
    ambiguities: list[str] | None = None,
) -> ReadinessResult:
    """Return whether the spec is complete and valid enough to program.

    The LLM cannot set this result. Warnings never block readiness.
    """
    spec = state.spec
    missing = sorted(
        field for field in REQUIRED_FOR_BASELINE if getattr(spec, field) is None
    )
    invalid: list[str] = list(extra_invalid or [])
    conflicts: list[str] = []
    warnings: list[str] = list(extra_warnings or [])

    _check_positive(spec, "site_capacity_mw", invalid)
    _check_positive_int(spec, "number_of_nodes", invalid)
    _check_positive_int(spec, "gpus_per_node", invalid)
    if spec.gpu_idle_w is not None and spec.gpu_idle_w < 0:
        invalid.append("gpu_idle_w")
    if spec.gpu_max_w is not None and spec.gpu_max_w <= 0:
        invalid.append("gpu_max_w")
    if (
        spec.gpu_idle_w is not None
        and spec.gpu_max_w is not None
        and spec.gpu_max_w <= spec.gpu_idle_w
    ):
        conflicts.extend(["gpu_idle_w", "gpu_max_w"])
        if "gpu_max_w" not in invalid:
            invalid.append("gpu_max_w")
    _check_unit_interval_open_closed(spec, "psu_efficiency", invalid)
    if spec.pue is not None and spec.pue < 1:
        invalid.append("pue")
    _check_unit_interval_open_closed(spec, "power_factor", invalid)
    _check_positive(spec, "duration_hours", invalid)
    _check_positive_int(spec, "timestep_seconds", invalid)
    if spec.max_ramp_mw_per_min is not None and spec.max_ramp_mw_per_min <= 0:
        invalid.append("max_ramp_mw_per_min")
    _check_workload_model(spec, invalid)

    invalid = _unique(invalid)
    conflicts = _unique(conflicts)
    ready = not missing and not invalid and not conflicts
    questions = build_clarification_questions(
        spec,
        missing_fields=missing,
        invalid_fields=invalid,
        conflicting_fields=conflicts,
        ambiguities=ambiguities if ambiguities is not None else state.ambiguities,
        unreadable_fields=extra_invalid,
    )
    return ReadinessResult(
        ready=ready,
        missing_fields=missing,
        invalid_fields=invalid,
        conflicting_fields=conflicts,
        warnings=warnings,
        clarification_questions=questions,
    )


def build_clarification_questions(
    spec: DataCenterSpec,
    *,
    missing_fields: list[str],
    invalid_fields: list[str],
    conflicting_fields: list[str],
    ambiguities: list[str] | None = None,
    unreadable_fields: list[str] | None = None,
) -> list[str]:
    """Build a short prioritized question list that recovers blocking defects."""
    questions: list[str] = []
    context = _known_summary(spec)
    missing_set = set(missing_fields)
    covered: set[str] = set()

    for field in conflicting_fields:
        if field in covered:
            continue
        if field in {"gpu_idle_w", "gpu_max_w"}:
            questions.append(
                f"{context}GPU idle power must be less than GPU max power. "
                f"You provided idle={spec.gpu_idle_w} W and max={spec.gpu_max_w} W. "
                "What valid idle and max GPU power assumptions should be used?"
            )
            covered.update({"gpu_idle_w", "gpu_max_w"})
        elif len(questions) < MAX_CLARIFICATION_QUESTIONS:
            questions.append(
                f"{context}The value for {FIELD_LABELS.get(field, field)} conflicts "
                "with another requirement. What value should be used?"
            )
            covered.add(field)
        if len(questions) >= MAX_CLARIFICATION_QUESTIONS:
            return questions

    for field in invalid_fields:
        if field in covered:
            continue
        value = getattr(spec, field, None)
        label = FIELD_LABELS.get(field, field)
        if field in (unreadable_fields or []):
            units = ""
            if field in QUANTITY_FIELDS:
                units = " Include the power unit (W, kW, MW or GW)"
                units += " and time basis (per second, minute or hour)." if field == RAMP_FIELD else "."
            questions.append(f"Could not use the update for {label}. What value should be used?{units}")
        else:
            questions.append(
                f"{context}{label} is invalid"
                + (f" ({value})" if value is not None else "")
                + ". What valid value should be used?"
            )
        covered.add(field)
        if len(questions) >= MAX_CLARIFICATION_QUESTIONS:
            return questions

    remaining_missing = [field for field in QUESTION_PRIORITY if field in missing_set]
    for field in remaining_missing:
        if field in covered:
            continue
        group = _group_for(field)
        if group and group & missing_set:
            members = [member for member in QUESTION_PRIORITY if member in group]
            if field != members[0] and members[0] in missing_set:
                continue
            questions.append(_group_question(spec, group, context))
            covered.update(group)
        else:
            questions.append(_field_question(field, context))
            covered.add(field)
        if len(questions) >= MAX_CLARIFICATION_QUESTIONS:
            return questions

    for ambiguity in ambiguities or []:
        if len(questions) >= MAX_CLARIFICATION_QUESTIONS:
            break
        text = ambiguity.strip()
        if text and text not in questions:
            questions.append(f"{context}{text}")

    return questions[:MAX_CLARIFICATION_QUESTIONS]


def _check_positive(spec: DataCenterSpec, field: str, invalid: list[str]) -> None:
    value = getattr(spec, field)
    if value is not None and value <= 0:
        invalid.append(field)


def _check_positive_int(spec: DataCenterSpec, field: str, invalid: list[str]) -> None:
    value = getattr(spec, field)
    if value is not None and value <= 0:
        invalid.append(field)


def _check_unit_interval_open_closed(
    spec: DataCenterSpec,
    field: str,
    invalid: list[str],
) -> None:
    value = getattr(spec, field)
    if value is not None and not (0 < value <= 1):
        invalid.append(field)


def _check_workload_model(spec: DataCenterSpec, invalid: list[str]) -> None:
    """Structural checks only. Never invent a model; absence is allowed."""
    model = spec.workload_model
    if model is None:
        return
    if not model.job_classes:
        invalid.append("workload_model")
        return
    share_sum = sum(float(job.gpu_share) for job in model.job_classes)
    if share_sum <= 0 or share_sum > 1.0 + 1e-9:
        invalid.append("workload_model")
    for job in model.job_classes:
        if job.mean_duration_seconds <= 0:
            invalid.append("workload_model")
            break
        if (
            job.arrival_rate_per_hour is not None
            and job.arrival_rate_per_hour <= 0
        ):
            invalid.append("workload_model")
            break


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _group_for(field: str) -> frozenset[str] | None:
    for group in QUESTION_GROUPS:
        if field in group:
            return group
    return None


def _known_summary(spec: DataCenterSpec) -> str:
    parts: list[str] = []
    if spec.site_capacity_mw is not None:
        parts.append(f"a {spec.site_capacity_mw:g} MW site")
    if spec.number_of_nodes is not None:
        parts.append(f"{spec.number_of_nodes:,} nodes")
    if spec.gpus_per_node is not None:
        parts.append(f"{spec.gpus_per_node} GPUs per node")
    if spec.pue is not None:
        parts.append(f"PUE {spec.pue:g}")
    if spec.workload_type is not None:
        parts.append(f"{spec.workload_type} workload")
    if not parts:
        return ""
    if len(parts) == 1:
        return f"You specified {parts[0]}. "
    return f"You specified {', '.join(parts[:-1])}, and {parts[-1]}. "


def _group_question(spec: DataCenterSpec, group: frozenset[str], context: str) -> str:
    if group == frozenset({"number_of_nodes", "gpus_per_node"}):
        return (
            f"{context}How many nodes and how many GPUs per node should be modeled?"
        )
    if group == frozenset({"gpu_idle_w", "gpu_max_w"}):
        return (
            f"{context}What GPU idle and maximum electrical power in watts should be used?"
        )
    if group == frozenset({"duration_hours", "timestep_seconds"}):
        return (
            f"{context}What simulation duration in hours and timestep in seconds "
            "should be used?"
        )
    labels = [FIELD_LABELS[field] for field in QUESTION_PRIORITY if field in group]
    return f"{context}Please provide {', '.join(labels)}."


def _field_question(field: str, context: str) -> str:
    prompts = {
        "site_capacity_mw": "What is the target site electrical capacity in MW?",
        "workload_type": (
            "What workload type should be modeled "
            "(training, inference, mixed, or synthetic)?"
        ),
        "psu_efficiency": "What PSU efficiency (0 to 1] should be assumed?",
        "pue": "What PUE should be used?",
        "power_factor": "What power factor (0 to 1] should be used?",
        "max_ramp_mw_per_min": "What maximum ramp rate in MW per minute should be used?",
    }
    return context + prompts.get(
        field, f"What {FIELD_LABELS.get(field, field)} should be used?"
    )
