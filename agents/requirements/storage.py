"""Persist canonical requirements state and append-only history."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agents.requirements.schema import RequirementsState

STATE_FILENAME = "requirements_state.json"
HISTORY_FILENAME = "requirements_history.jsonl"

EVENT_USER_MESSAGE = "USER_MESSAGE"
EVENT_EXTRACTION_RESULT = "EXTRACTION_RESULT"
EVENT_STATE_UPDATED = "STATE_UPDATED"
EVENT_VALIDATION_RESULT = "VALIDATION_RESULT"
EVENT_COMMUNICATOR_REVIEW = "COMMUNICATOR_REVIEW"
EVENT_CLARIFICATION_REQUESTED = "CLARIFICATION_REQUESTED"
EVENT_REQUIREMENTS_READY = "REQUIREMENTS_READY"


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def run_directory(runs_dir: Path | str, run_id: str) -> Path:
    path = Path(runs_dir) / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def state_path(runs_dir: Path | str, run_id: str) -> Path:
    return run_directory(runs_dir, run_id) / STATE_FILENAME


def history_path(runs_dir: Path | str, run_id: str) -> Path:
    return run_directory(runs_dir, run_id) / HISTORY_FILENAME


def save_state(state: RequirementsState, runs_dir: Path | str) -> Path:
    path = state_path(runs_dir, state.run_id)
    path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_state(runs_dir: Path | str, run_id: str) -> RequirementsState:
    path = state_path(runs_dir, run_id)
    return RequirementsState.model_validate_json(path.read_text(encoding="utf-8"))


def state_exists(runs_dir: Path | str, run_id: str) -> bool:
    return state_path(runs_dir, run_id).is_file()


def _json_default(value: object) -> object:
    """Serialize nested Pydantic models (e.g. WorkloadModel) for history JSONL."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def append_history(
    runs_dir: Path | str,
    run_id: str,
    event: str,
    payload: dict[str, Any],
    revision_number: int,
) -> None:
    record = {
        "event": event,
        "revision_number": revision_number,
        "timestamp": utc_now(),
        "payload": payload,
    }
    path = history_path(runs_dir, run_id)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=_json_default) + "\n")


def read_history(runs_dir: Path | str, run_id: str) -> list[dict[str, Any]]:
    path = history_path(runs_dir, run_id)
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events
