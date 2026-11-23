"""Optimization artifacts and compact event history.

Stores IDs and hashes only. Never entire source files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from engine.optimization.models import OptimizationConfig, OptimizationResult
from agents.requirements.storage import append_history, run_directory, utc_now

EVENT_OPTIMIZATION_STARTED = "OPTIMIZATION_STARTED"
EVENT_BASELINE_EVALUATED = "BASELINE_EVALUATED"
EVENT_ITERATION_STARTED = "ITERATION_STARTED"
EVENT_CANDIDATE_GENERATION_STARTED = "CANDIDATE_GENERATION_STARTED"
EVENT_CANDIDATE_GENERATED = "CANDIDATE_GENERATED"
EVENT_CANDIDATE_EVALUATION_STARTED = "CANDIDATE_EVALUATION_STARTED"
EVENT_CANDIDATE_EVALUATED = "CANDIDATE_EVALUATED"
EVENT_CANDIDATE_REPEATED = "CANDIDATE_REPEATED"
EVENT_ITERATION_COMPLETED = "ITERATION_COMPLETED"
EVENT_STOP_CONDITION_MET = "STOP_CONDITION_MET"
EVENT_OPTIMIZATION_COMPLETED = "OPTIMIZATION_COMPLETED"
EVENT_OPTIMIZATION_FAILED = "OPTIMIZATION_FAILED"

OPTIMIZATION_DIRNAME = "optimization"
RESULT_FILENAME = "optimization_result.json"
CONFIG_FILENAME = "optimization_config.json"
HISTORY_FILENAME = "history.jsonl"


def optimization_root(runs_dir: Path | str, run_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / OPTIMIZATION_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def next_optimization_id(runs_dir: Path | str, run_id: str) -> str:
    root = optimization_root(runs_dir, run_id)
    numbers: list[int] = []
    for path in root.glob("optimization_*"):
        suffix = path.name.removeprefix("optimization_")
        if suffix.isdigit():
            numbers.append(int(suffix))
    return f"optimization_{max(numbers, default=0) + 1:03d}"


def optimization_directory(
    runs_dir: Path | str,
    run_id: str,
    optimization_id: str,
) -> Path:
    path = optimization_root(runs_dir, run_id) / optimization_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_optimization_config(
    runs_dir: Path | str,
    run_id: str,
    optimization_id: str,
    config: OptimizationConfig,
) -> Path:
    directory = optimization_directory(runs_dir, run_id, optimization_id)
    target = directory / CONFIG_FILENAME
    target.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return target


def write_optimization_result(
    runs_dir: Path | str,
    result: OptimizationResult,
) -> Path:
    directory = optimization_directory(runs_dir, result.run_id, result.optimization_id)
    target = directory / RESULT_FILENAME
    target.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return target


def load_optimization_result(
    runs_dir: Path | str,
    run_id: str,
    optimization_id: str,
) -> OptimizationResult:
    path = optimization_directory(runs_dir, run_id, optimization_id) / RESULT_FILENAME
    return OptimizationResult.model_validate_json(path.read_text(encoding="utf-8"))


class OptimizationHistory:
    """Appends to the run history and a local optimization history.jsonl."""

    def __init__(self, runs_dir: Path | str, run_id: str, optimization_id: str) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id
        self.optimization_id = optimization_id
        self.path = (
            optimization_directory(runs_dir, run_id, optimization_id) / HISTORY_FILENAME
        )

    def append(self, event: str, payload: dict[str, Any]) -> None:
        enriched = {"optimization_id": self.optimization_id, **payload}
        append_history(self.runs_dir, self.run_id, event, enriched, revision_number=0)
        record = {
            "event": event,
            "timestamp": utc_now(),
            "payload": enriched,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            # Reuse requirements history encoder so nested Pydantic models
            # (e.g. WorkloadModel in payloads) serialize cleanly.
            from agents.requirements.storage import _json_default

            handle.write(json.dumps(record, default=_json_default) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
