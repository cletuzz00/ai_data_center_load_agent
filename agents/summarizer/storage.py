"""Summarizer artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.summarizer.models import SummaryContext, SummaryResult

EVENT_SUMMARIZER_STARTED = "summarizer_started"
EVENT_SUMMARIZER_PROMPT_BUILT = "summarizer_prompt_built"
EVENT_SUMMARIZER_LLM_COMPLETED = "summarizer_llm_completed"
EVENT_SUMMARIZER_FAILED = "summarizer_failed"
EVENT_SUMMARIZER_COMPLETED = "summarizer_completed"


def summarizer_dir(runs_dir: str | Path, run_id: str, summary_id: str) -> Path:
    return Path(runs_dir) / run_id / "summarizer" / summary_id


def write_summarizer_artifacts(
    runs_dir: str | Path,
    result: SummaryResult,
    *,
    context: SummaryContext | None = None,
    prompt: str | None = None,
    raw_response: str | None = None,
) -> Path:
    out = summarizer_dir(runs_dir, result.run_id, result.summary_id)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary_result.json").write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
    if context is not None:
        (out / "summary_context.json").write_text(
            context.model_dump_json(indent=2),
            encoding="utf-8",
        )
    if prompt is not None:
        (out / "prompt.txt").write_text(prompt, encoding="utf-8")
    if raw_response is not None:
        (out / "raw_response.txt").write_text(raw_response, encoding="utf-8")
    return out


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
