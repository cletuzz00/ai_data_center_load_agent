"""LLM protocol, JSON payload parser, and deterministic mock."""

from __future__ import annotations

import re
from typing import Protocol

from shared.llm.parse import parse_model
from agents.requirements.policy import FIELD_LABELS
from agents.requirements.schema import RequirementsExtraction
from agents.requirements.units import NUMBER, POWER_UNIT, RAMP_FIELD, RATE_SEPARATOR


class RequirementsLLM(Protocol):
    def extract_requirements(self, prompt: str) -> RequirementsExtraction:
        """Map a prompt to a structured extraction. Must not decide readiness."""


def parse_extraction_payload(content: str) -> RequirementsExtraction:
    """Parse fenced or raw JSON into RequirementsExtraction.

    Fallback order matches ope-agent parse_agent_output: labeled fence, any
    fence, then raw JSON. Any readiness keys are dropped.
    """
    return parse_model(
        content,
        RequirementsExtraction,
        drop_keys=("ready", "ready_for_programming"),
    )


class MockRequirementsLLM:
    """Deterministic extractor for tests and local demos. No network."""

    def __init__(
        self,
        canned: list[RequirementsExtraction] | None = None,
    ) -> None:
        self._canned = list(canned or [])

    def extract_requirements(self, prompt: str) -> RequirementsExtraction:
        if self._canned:
            return self._canned.pop(0)
        message = _latest_user_message(prompt)
        return extract_from_user_text(message)


# This mock recognizes labeled quantities, not arbitrary engineering prose.
# Bind by labels (in either order), never by the magnitude or the first MW in
# a brief. Preserve the literal span: merge handles conversion and validation.
_LABELS = {
    "site_capacity_mw": (
        r"(?:(?:site|facility)(?:\s+(?:electrical|power))?(?:\s+cap(?:acity)?)?"
        r"|capacity|(?:AI\s+)?data[\s-]*cent(?:er|re))"
    ),
    "gpu_idle_w": r"(?:GPU\s+)?idle(?:\s+GPU)?(?:\s+power)?",
    "gpu_max_w": r"(?:GPU\s+)?(?:max(?:imum)?|peak)(?:\s+GPU)?(?:\s+power)?(?!\s+ramp)",
    "cpu_power_w": r"CPU(?:\s+power)?",
    "memory_power_w": r"(?:memory|RAM)(?:\s+power)?",
    "other_node_power_w": r"(?:other|miscellaneous)(?:[- ](?:per[- ])?node)?(?:\s+power)?",
    RAMP_FIELD: r"(?:max(?:imum)?\s+)?ramp(?:[- ](?:rate|limit)){0,2}",
}
# Also capture bare numbers, unsupported W-like units and time denominators.
# They must produce invalid-field clarification, not a silently omitted or
# truncated value. "per node"/"per GPU" describe the component, not a rate.
_SOURCE_VALUE = (
    rf"(?<![\w.,/+-])(?P<value>{NUMBER}"
    rf"(?:\s*(?:{POWER_UNIT}|[a-z]*w(?:h|atts?)?)\b"
    rf"(?:{RATE_SEPARATOR}(?!(?:node|GPU)\b)[a-z]*)?)?)"
)
_LINK = r"\s*(?:(?:is|of|to|at|was|draws?|uses?|equals?|limited to|capped at)\s+|[:=]\s*)?"


def _labeled_quantities(message: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    used_spans: set[tuple[int, int]] = set()
    for label_first in (True, False):
        for field, label in _LABELS.items():
            if field in fields:
                continue
            label = rf"\b(?:{label})\b"
            if field == "site_capacity_mw" and not label_first:
                # e.g. "5.7 MW NERSC Cori-class HPC facility" in the sample
                # briefs. Don't scan across arbitrary prose for the next site.
                label = rf"(?:(?-i:[A-Z][\w/-]*)\s+){{0,4}}{label}"
            pattern = (
                rf"{label}(?:\s*\((?P<header_unit>[^()\n]+)\))?{_LINK}{_SOURCE_VALUE}"
                if label_first else rf"{_SOURCE_VALUE}\s+(?:at\s+)?{label}"
            )
            for match in re.finditer(pattern, message, re.IGNORECASE):
                if match.span("value") not in used_spans:
                    value = match["value"]
                    # "capacity (kW): 4000" supplies an explicit local unit.
                    if label_first and match["header_unit"]:
                        value = f"{value} {match['header_unit'].strip()}"
                    fields[field] = value
                    used_spans.add(match.span("value"))
                    break
    return fields


def ground_power_extraction(
    extraction: RequirementsExtraction, prompt: str
) -> RequirementsExtraction:
    """Keep the original quantity, not a model's conversion or implied unit.

    Prefer an identifiable source span. For other phrasing the extractor must
    supply a unit-bearing string. Direct numeric spec APIs bypass this boundary.
    """
    fields = dict(extraction.extracted_fields)
    if not fields.keys() & _LABELS.keys():
        return extraction
    message = _latest_user_message(prompt).strip()
    quantities = _labeled_quantities(message)
    requested = [name for name in fields.keys() & _LABELS.keys() if fields[name] is not None]
    single_quantity = (
        message if len(requested) == 1 and re.fullmatch(_SOURCE_VALUE, message, re.I)
        else None
    )
    for field, value in extraction.extracted_fields.items():
        if field not in _LABELS or value is None or isinstance(value, bool):
            continue
        # A message can mention an old level and a correction. Don't replace
        # a verbatim unit-bearing extraction with the first regex match.
        if isinstance(value, str) and not re.fullmatch(NUMBER, value.strip()):
            literal = re.escape(value.strip())
            if re.search(rf"(?<![\w.,+-]){literal}(?![\w/])", message):
                continue
        if field in quantities:
            fields[field] = quantities[field]
        elif single_quantity is not None:
            fields[field] = single_quantity
        elif isinstance(value, (int, float)):
            # A bare amount remains a string so merge asks for the missing unit.
            fields[field] = str(value)
    return extraction.model_copy(update={"extracted_fields": fields})


def extract_from_user_text(message: str) -> RequirementsExtraction:
    fields: dict[str, object] = {}
    questions: list[str] = []
    for field, value in _labeled_quantities(message).items():
        if re.fullmatch(NUMBER, value):
            label = FIELD_LABELS[field].partition(" (")[0]
            units = "power unit (W, kW, MW or GW)"
            if field == RAMP_FIELD:
                units += " and time basis (per second, minute or hour)"
            questions.append(f"For {label} '{value}', what {units} did you mean?")
        elif field == RAMP_FIELD and re.fullmatch(rf"{NUMBER}\s*{POWER_UNIT}", value):
            questions.append(f"For the ramp limit '{value}', is that per second, minute or hour?")
        else:
            fields[field] = value

    nodes = re.search(r"(\d[\d,]*)\s+(?:GPU\s+)?nodes?\b", message, re.IGNORECASE)
    if nodes:
        fields["number_of_nodes"] = int(nodes.group(1).replace(",", ""))

    gpus = re.search(
        r"(\d+)\s*GPUs?(?:-equivalent\s+accelerators?)?\s+(?:per\s+node|each)\b",
        message,
        re.IGNORECASE,
    )
    if gpus:
        fields["gpus_per_node"] = int(gpus.group(1))
    else:
        single_count = re.search(r"\b(\d+)\s+GPUs?\b(?![-\s]+nodes?)", message, re.IGNORECASE)
        if single_count:
            fields["gpus_per_node"] = int(single_count.group(1))

    pue = re.search(
        r"PUE(?:\s+is|\s+to|=)?\s+(\d+(?:\.\d+)?)",
        message,
        re.IGNORECASE,
    )
    if pue:
        fields["pue"] = float(pue.group(1))

    power_factor = re.search(
        r"power\s+factor(?:\s+is|=)?\s+(\d+(?:\.\d+)?)",
        message,
        re.IGNORECASE,
    )
    if power_factor:
        fields["power_factor"] = float(power_factor.group(1))

    efficiency = re.search(
        r"(?:PSU\s+)?efficiency(?:\s+is|=)?\s+(\d+(?:\.\d+)?)",
        message,
        re.IGNORECASE,
    )
    if efficiency:
        fields["psu_efficiency"] = float(efficiency.group(1))

    cooling = re.search(rf"\bcooling fraction of overhead{_LINK}({NUMBER})", message, re.I)
    if cooling:
        fields["cooling_fraction_of_overhead"] = float(cooling[1].replace(",", ""))

    workload = re.search(
        rf"workload(?:\s+type)?{_LINK}(training|inference|mixed|synthetic)\b",
        message,
        re.IGNORECASE,
    )
    if workload:
        fields["workload_type"] = workload.group(1).lower()

    duration = re.search(
        r"duration(?:\s+is|=)?\s+(\d+(?:\.\d+)?)\s*hours?",
        message,
        re.IGNORECASE,
    )
    if not duration:
        duration = re.search(r"(\d+(?:\.\d+)?)\s*[- ]hours?\s+(?:electrical\s+)?load profile", message, re.I)
    if duration:
        fields["duration_hours"] = float(duration.group(1))
    elif re.search(r"(\d+(?:\.\d+)?)\s*hours?", message, re.IGNORECASE) and "duration" in message.lower():
        hour_match = re.search(r"(\d+(?:\.\d+)?)\s*hours?", message, re.IGNORECASE)
        if hour_match:
            fields["duration_hours"] = float(hour_match.group(1))

    timestep = re.search(
        r"timestep(?:\s+is|=)?\s+(\d+)\s*seconds?",
        message,
        re.IGNORECASE,
    )
    if timestep:
        fields["timestep_seconds"] = int(timestep.group(1))

    seed = re.search(r"seed(?:\s+is|=)?\s+(\d+)", message, re.IGNORECASE)
    if seed:
        fields["random_seed"] = int(seed.group(1))

    return RequirementsExtraction(extracted_fields=fields, clarification_questions=questions)


def _latest_user_message(prompt: str) -> str:
    marker = "### LATEST USER MESSAGE"
    if marker not in prompt:
        return prompt
    tail = prompt.split(marker, 1)[1]
    next_heading = tail.find("\n### ")
    if next_heading == -1:
        return tail.strip()
    return tail[:next_heading].strip()
