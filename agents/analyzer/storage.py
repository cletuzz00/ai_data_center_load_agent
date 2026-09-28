"""Persist AnalysisResult artifacts and history events."""

from __future__ import annotations

from pathlib import Path

from agents.analyzer.models import AnalysisResult
from agents.requirements.storage import append_history, run_directory

EVENT_ANALYSIS_STARTED = "ANALYSIS_STARTED"
EVENT_ANALYZER_PROMPT_BUILT = "ANALYZER_PROMPT_BUILT"
EVENT_ANALYZER_LLM_COMPLETED = "ANALYZER_LLM_COMPLETED"
EVENT_ANALYSIS_VALIDATED = "ANALYSIS_VALIDATED"
EVENT_ANALYSIS_SAVED = "ANALYSIS_SAVED"
EVENT_ANALYSIS_FAILED = "ANALYSIS_FAILED"

RESULT_FILENAME = "analysis_result.json"
PROMPT_FILENAME = "analyzer_prompt.txt"
RESPONSE_FILENAME = "analyzer_response.json"


def analysis_directory(runs_dir: Path | str, run_id: str, analysis_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / "analysis" / analysis_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_analysis_artifacts(
    runs_dir: Path | str,
    result: AnalysisResult,
    *,
    prompt: str | None = None,
    response_json: str | None = None,
) -> Path:
    directory = analysis_directory(runs_dir, result.run_id, result.analysis_id)
    (directory / RESULT_FILENAME).write_text(
        result.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    if prompt is not None:
        (directory / PROMPT_FILENAME).write_text(prompt, encoding="utf-8")
    if response_json is not None:
        (directory / RESPONSE_FILENAME).write_text(response_json + "\n", encoding="utf-8")
    append_history(
        runs_dir,
        result.run_id,
        EVENT_ANALYSIS_SAVED,
        {
            "analysis_id": result.analysis_id,
            "status": result.status,
            "candidate_state": result.candidate_state,
            "recommended_next_action": result.recommended_next_action,
            "path": str(directory / RESULT_FILENAME),
        },
        revision_number=0,
    )
    return directory
