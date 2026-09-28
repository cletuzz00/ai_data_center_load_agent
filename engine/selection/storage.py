"""Selection artifacts and compact event history. IDs/hashes only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.requirements.storage import append_history, run_directory, utc_now
from engine.selection.models import CandidateComparisonRecord, SelectionResult

EVENT_SELECTION_STARTED = "SELECTION_STARTED"
EVENT_CANDIDATE_ELIGIBILITY_CHECKED = "CANDIDATE_ELIGIBILITY_CHECKED"
EVENT_CANDIDATES_COMPARED = "CANDIDATES_COMPARED"
EVENT_CANDIDATE_SELECTED = "CANDIDATE_SELECTED"
EVENT_NO_ELIGIBLE_CANDIDATE = "NO_ELIGIBLE_CANDIDATE"
EVENT_SELECTION_COMPLETED = "SELECTION_COMPLETED"
EVENT_SELECTION_FAILED = "SELECTION_FAILED"

SELECTION_DIRNAME = "selection"
RESULT_FILENAME = "selection_result.json"
COMPARISON_FILENAME = "candidate_comparison.json"
REPORT_FILENAME = "selection_report.md"
HISTORY_FILENAME = "history.jsonl"


def selection_root(runs_dir: Path | str, run_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / SELECTION_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def next_selection_id(runs_dir: Path | str, run_id: str) -> str:
    root = selection_root(runs_dir, run_id)
    numbers: list[int] = []
    for path in root.glob("selection_*"):
        suffix = path.name.removeprefix("selection_")
        if suffix.isdigit():
            numbers.append(int(suffix))
    return f"selection_{max(numbers, default=0) + 1:03d}"


def selection_directory(
    runs_dir: Path | str,
    run_id: str,
    selection_id: str,
) -> Path:
    path = selection_root(runs_dir, run_id) / selection_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_selection_result(
    runs_dir: Path | str,
    result: SelectionResult,
    *,
    report_markdown: str | None = None,
) -> Path:
    directory = selection_directory(runs_dir, result.run_id, result.selection_id)
    (directory / RESULT_FILENAME).write_text(
        result.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    comparison_payload = [
        record.model_dump(mode="json") for record in result.comparison_records
    ]
    (directory / COMPARISON_FILENAME).write_text(
        json.dumps(comparison_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    if report_markdown is not None:
        (directory / REPORT_FILENAME).write_text(report_markdown, encoding="utf-8")
    return directory


def load_selection_result(
    runs_dir: Path | str,
    run_id: str,
    selection_id: str,
) -> SelectionResult:
    path = selection_directory(runs_dir, run_id, selection_id) / RESULT_FILENAME
    return SelectionResult.model_validate_json(path.read_text(encoding="utf-8"))


def resolve_candidate_path(
    runs_dir: Path | str | None,
    run_id: str,
    candidate_id: str,
    *,
    baseline_generation_id: str | None = None,
) -> str | None:
    """Reference path only. Never copies or mutates candidate sources."""
    if runs_dir is None:
        return None
    root = Path(runs_dir) / run_id
    if candidate_id == "baseline":
        if baseline_generation_id is None:
            return None
        path = root / "programmer" / baseline_generation_id / "baseline.py"
        return str(path) if path.is_file() else str(path)
    path = root / "candidates" / candidate_id / "candidate.py"
    return str(path)


class SelectionHistory:
    def __init__(self, runs_dir: Path | str, run_id: str, selection_id: str) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id
        self.selection_id = selection_id
        self.path = selection_directory(runs_dir, run_id, selection_id) / HISTORY_FILENAME

    def append(self, event: str, payload: dict[str, Any]) -> None:
        enriched = {"selection_id": self.selection_id, **payload}
        append_history(self.runs_dir, self.run_id, event, enriched, revision_number=0)
        record = {
            "event": event,
            "timestamp": utc_now(),
            "payload": enriched,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


def dump_comparison_records(records: list[CandidateComparisonRecord]) -> list[dict]:
    return [r.model_dump(mode="json") for r in records]
