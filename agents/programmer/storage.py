"""Persist Programmer Agent artifacts under runs/<run_id>/programmer/."""

from __future__ import annotations

import json
from pathlib import Path

from agents.programmer.models import ProgrammerResult
from agents.requirements.storage import run_directory

PROGRAMMER_DIRNAME = "programmer"
BASELINE_FILENAME = "baseline.py"
RESULT_FILENAME = "programmer_result.json"
PROMPT_FILENAME = "programmer_prompt.txt"
LATEST_FILENAME = "latest.json"


def programmer_root(runs_dir: Path | str, run_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / PROGRAMMER_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def next_generation_id(runs_dir: Path | str, run_id: str) -> str:
    root = programmer_root(runs_dir, run_id)
    numbers: list[int] = []
    for path in root.glob("generation_*"):
        suffix = path.name.removeprefix("generation_")
        if suffix.isdigit():
            numbers.append(int(suffix))
    return f"generation_{max(numbers, default=0) + 1:03d}"


def generation_dir(runs_dir: Path | str, run_id: str, generation_id: str) -> Path:
    path = programmer_root(runs_dir, run_id) / generation_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_generation_artifacts(
    result: ProgrammerResult,
    prompt: str,
    runs_dir: Path | str,
    *,
    promote: bool,
) -> Path:
    directory = generation_dir(runs_dir, result.run_id, result.generation_id)
    (directory / BASELINE_FILENAME).write_text(result.source_code, encoding="utf-8")
    (directory / RESULT_FILENAME).write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (directory / PROMPT_FILENAME).write_text(prompt, encoding="utf-8")
    if promote:
        root = programmer_root(runs_dir, result.run_id)
        (root / BASELINE_FILENAME).write_text(result.source_code, encoding="utf-8")
        (root / RESULT_FILENAME).write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (root / LATEST_FILENAME).write_text(
            json.dumps(
                {
                    "generation_id": result.generation_id,
                    "output_file": result.output_file,
                    "status": result.status,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return directory / BASELINE_FILENAME
