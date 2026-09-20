"""Parse fenced or raw JSON from an LLM response."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel

_JSON_FENCE = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE = re.compile(r"```\s*(.*?)```", re.DOTALL)

T = TypeVar("T", bound=BaseModel)


def parse_json_object(content: str) -> dict:
    """Return the first JSON object in fenced or raw model output."""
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


def parse_model(
    content: str,
    model_type: type[T],
    *,
    drop_keys: tuple[str, ...] = (),
) -> T:
    payload = parse_json_object(content)
    for key in drop_keys:
        payload.pop(key, None)
    return model_type.model_validate(payload)
