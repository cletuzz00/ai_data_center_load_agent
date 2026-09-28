"""Persist ElectricalValidationResult and append history events."""

from __future__ import annotations

from pathlib import Path

from agents.requirements.storage import append_history, run_directory
from engine.validation.models import ElectricalValidationResult
from engine.validation.reporting import render_validation_report

EVENT_ELECTRICAL_VALIDATION_STARTED = "ELECTRICAL_VALIDATION_STARTED"
EVENT_VALIDATION_CHECK_COMPLETED = "VALIDATION_CHECK_COMPLETED"
EVENT_BLOCKING_VIOLATION_FOUND = "BLOCKING_VIOLATION_FOUND"
EVENT_ELECTRICAL_VALIDATION_COMPLETED = "ELECTRICAL_VALIDATION_COMPLETED"
EVENT_ELECTRICAL_VALIDATION_FAILED = "ELECTRICAL_VALIDATION_FAILED"
EVENT_VALIDATION_REPORT_SAVED = "VALIDATION_REPORT_SAVED"

RESULT_FILENAME = "electrical_validation_result.json"
REPORT_FILENAME = "validation_report.md"


def validation_directory(runs_dir: Path | str, run_id: str, validation_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / "validation" / validation_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_validation_artifacts(
    runs_dir: Path | str,
    result: ElectricalValidationResult,
) -> Path:
    directory = validation_directory(runs_dir, result.run_id, result.validation_id)
    result_path = directory / RESULT_FILENAME
    result_path.write_text(
        result.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    report_path = directory / REPORT_FILENAME
    report_path.write_text(render_validation_report(result), encoding="utf-8")
    append_history(
        runs_dir,
        result.run_id,
        EVENT_VALIDATION_REPORT_SAVED,
        {
            "validation_id": result.validation_id,
            "result_path": str(result_path),
            "report_path": str(report_path),
        },
        revision_number=0,
    )
    return directory
