"""Candidate ID allocation and artifact layout under runs/<run_id>/candidates/."""

from __future__ import annotations

from pathlib import Path

from agents.pcoder.diff import unified_diff
from agents.pcoder.hashing import sha256_text
from agents.pcoder.models import PCoderResult
from agents.requirements.storage import run_directory

CANDIDATE_FILENAME = "candidate.py"
RESULT_FILENAME = "pcoder_result.json"
PROMPT_FILENAME = "pcoder_prompt.txt"
DIFF_FILENAME = "candidate.diff"


def candidates_root(runs_dir: Path | str, run_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / "candidates"
    path.mkdir(parents=True, exist_ok=True)
    return path


def next_candidate_id(runs_dir: Path | str, run_id: str) -> str:
    root = candidates_root(runs_dir, run_id)
    numbers: list[int] = []
    for path in root.glob("candidate_*"):
        suffix = path.name.removeprefix("candidate_")
        if suffix.isdigit():
            numbers.append(int(suffix))
    return f"candidate_{max(numbers, default=0) + 1:03d}"


def candidate_dir(runs_dir: Path | str, run_id: str, candidate_id: str) -> Path:
    path = candidates_root(runs_dir, run_id) / candidate_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_candidate_source_file(
    runs_dir: Path | str,
    run_id: str,
    source_candidate_id: str,
) -> Path | None:
    """Return path to prior candidate.py, or None for baseline (caller supplies text)."""
    if source_candidate_id == "baseline":
        return None
    path = candidates_root(runs_dir, run_id) / source_candidate_id / CANDIDATE_FILENAME
    return path if path.is_file() else None


def write_candidate_artifacts(
    runs_dir: Path | str,
    result: PCoderResult,
    *,
    source_before: str,
    prompt: str | None = None,
) -> Path:
    """Persist candidate only for successful generation. Never touches baseline.py."""
    directory = candidate_dir(runs_dir, result.run_id, result.candidate_id)
    candidate_path = directory / CANDIDATE_FILENAME
    candidate_path.write_text(result.source_code, encoding="utf-8")
    (directory / RESULT_FILENAME).write_text(
        result.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    if prompt is not None:
        (directory / PROMPT_FILENAME).write_text(prompt, encoding="utf-8")
    diff_text = unified_diff(
        source_before,
        result.source_code,
        from_name=result.source_candidate_id,
        to_name=result.candidate_id,
    )
    diff_path = directory / DIFF_FILENAME
    diff_path.write_text(diff_text, encoding="utf-8")
    return directory


def verify_candidate_hash(path: Path, expected: str) -> bool:
    return sha256_text(path.read_text(encoding="utf-8")) == expected
