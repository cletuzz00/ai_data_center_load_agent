"""Persist JudgeAssessment artifacts and history events."""

from __future__ import annotations

from pathlib import Path

from agents.judge.models import JudgeAssessment
from agents.requirements.storage import append_history, run_directory

EVENT_JUDGE_STARTED = "JUDGE_STARTED"
EVENT_JUDGE_PROMPT_BUILT = "JUDGE_PROMPT_BUILT"
EVENT_JUDGE_LLM_COMPLETED = "JUDGE_LLM_COMPLETED"
EVENT_JUDGE_HARD_GATES_APPLIED = "JUDGE_HARD_GATES_APPLIED"
EVENT_JUDGE_ASSESSMENT_SAVED = "JUDGE_ASSESSMENT_SAVED"
EVENT_JUDGE_FAILED = "JUDGE_FAILED"

ASSESSMENT_FILENAME = "judge_assessment.json"
PROMPT_FILENAME = "judge_prompt.txt"
RESPONSE_FILENAME = "judge_response.json"


def judge_directory(runs_dir: Path | str, run_id: str, judge_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / "judge" / judge_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_judge_artifacts(
    runs_dir: Path | str,
    assessment: JudgeAssessment,
    *,
    prompt: str | None = None,
    response_json: str | None = None,
) -> Path:
    directory = judge_directory(runs_dir, assessment.run_id, assessment.judge_id)
    (directory / ASSESSMENT_FILENAME).write_text(
        assessment.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    if prompt is not None:
        (directory / PROMPT_FILENAME).write_text(prompt, encoding="utf-8")
    if response_json is not None:
        (directory / RESPONSE_FILENAME).write_text(response_json + "\n", encoding="utf-8")
    append_history(
        runs_dir,
        assessment.run_id,
        EVENT_JUDGE_ASSESSMENT_SAVED,
        {
            "judge_id": assessment.judge_id,
            "status": assessment.status,
            "verdict": assessment.verdict,
            "path": str(directory / ASSESSMENT_FILENAME),
        },
        revision_number=0,
    )
    return directory
