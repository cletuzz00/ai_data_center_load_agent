"""Persist Designer artifacts under runs/<run_id>/designer/."""

from __future__ import annotations

import json
from pathlib import Path

from agents.designer.models import DesignerResult, GeneratedTestFile
from agents.designer.paths import safe_relative_path
from agents.requirements.storage import run_directory

DESIGNER_DIRNAME = "designer"
LATEST_FILENAME = "latest.json"


def designer_root(runs_dir: Path | str, run_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / DESIGNER_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def next_design_id(runs_dir: Path | str, run_id: str) -> str:
    root = designer_root(runs_dir, run_id)
    numbers: list[int] = []
    for path in root.glob("design_*"):
        suffix = path.name.removeprefix("design_")
        if suffix.isdigit():
            numbers.append(int(suffix))
    return f"design_{max(numbers, default=0) + 1:03d}"


def design_dir(runs_dir: Path | str, run_id: str, design_id: str) -> Path:
    path = designer_root(runs_dir, run_id) / design_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_design_artifacts(
    result: DesignerResult,
    prompt: str,
    spec_json: str,
    files: list[GeneratedTestFile],
    runs_dir: Path | str,
    *,
    promote: bool,
) -> list[str]:
    directory = design_dir(runs_dir, result.run_id, result.design_id)
    (directory / "test_plan.json").write_text(
        result.test_plan.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (directory / "designer_result.json").write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (directory / "designer_prompt.txt").write_text(prompt, encoding="utf-8")
    (directory / "spec.json").write_text(spec_json, encoding="utf-8")

    written: list[str] = []
    for item in files:
        target = safe_relative_path(item.relative_path, directory)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(item.content, encoding="utf-8")
        written.append(str(target))

    if promote:
        root = designer_root(runs_dir, result.run_id)
        (root / LATEST_FILENAME).write_text(
            json.dumps(
                {
                    "design_id": result.design_id,
                    "status": result.status,
                    "spec_hash": result.spec_hash,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return written
