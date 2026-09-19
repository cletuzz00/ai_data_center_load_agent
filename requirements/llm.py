"""LLM protocol, JSON payload parser, and deterministic mock."""

from __future__ import annotations

import json
import re
from typing import Protocol

from requirements.schema import RequirementsExtraction

_JSON_FENCE = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE = re.compile(r"```\s*(.*?)```", re.DOTALL)


class RequirementsLLM(Protocol):
    def extract_requirements(self, prompt: str) -> RequirementsExtraction:
        """Map a prompt to a structured extraction. Must not decide readiness."""


def parse_extraction_payload(content: str) -> RequirementsExtraction:
    """Parse fenced or raw JSON into RequirementsExtraction.

    Fallback order matches ope-agent parse_agent_output: labeled fence, any
    fence, then raw JSON. Any readiness keys are dropped.
    """
    payload = _load_json_object(content)
    payload.pop("ready", None)
    payload.pop("ready_for_programming", None)
    return RequirementsExtraction.model_validate(payload)


def _load_json_object(content: str) -> dict:
    candidates = [content]
    fenced_json = _JSON_FENCE.findall(content)
    if fenced_json:
        candidates = fenced_json + candidates
    else:
        fenced_any = _ANY_FENCE.findall(content)
        if fenced_any:
            candidates = fenced_any + candidates
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate.strip())
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM response did not contain a JSON object") from last_error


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


def extract_from_user_text(message: str) -> RequirementsExtraction:
    fields: dict[str, object] = {}

    capacity = re.search(r"(\d+(?:\.\d+)?)\s*MW\b", message, re.IGNORECASE)
    if capacity:
        fields["site_capacity_mw"] = float(capacity.group(1))

    servers = re.search(r"([\d,]+)\s*servers?", message, re.IGNORECASE)
    if servers:
        fields["number_of_servers"] = int(servers.group(1).replace(",", ""))

    gpus = re.search(
        r"(\d+)\s*GPUs?(?:\s+per\s+server|\s+each)?",
        message,
        re.IGNORECASE,
    )
    if gpus:
        fields["gpus_per_server"] = int(gpus.group(1))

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

    idle = re.search(r"idle(?:\s+power)?\s+(\d+(?:\.\d+)?)\s*W", message, re.IGNORECASE)
    if idle:
        fields["gpu_idle_w"] = float(idle.group(1))

    maximum = re.search(
        r"(?:max(?:imum)?|peak)(?:\s+power)?\s+(\d+(?:\.\d+)?)\s*W",
        message,
        re.IGNORECASE,
    )
    if maximum:
        fields["gpu_max_w"] = float(maximum.group(1))

    efficiency = re.search(
        r"(?:PSU\s+)?efficiency(?:\s+is|=)?\s+(\d+(?:\.\d+)?)",
        message,
        re.IGNORECASE,
    )
    if efficiency:
        fields["psu_efficiency"] = float(efficiency.group(1))

    workload = re.search(
        r"workload(?:\s+type)?(?:\s+is|=)?\s+(training|inference|mixed|synthetic)",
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

    return RequirementsExtraction(extracted_fields=fields)


def _latest_user_message(prompt: str) -> str:
    marker = "### LATEST USER MESSAGE"
    if marker not in prompt:
        return prompt
    tail = prompt.split(marker, 1)[1]
    next_heading = tail.find("\n### ")
    if next_heading == -1:
        return tail.strip()
    return tail[:next_heading].strip()
