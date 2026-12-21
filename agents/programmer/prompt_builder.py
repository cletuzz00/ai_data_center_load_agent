"""Build a reproducible Programmer Agent prompt from spec and contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from agents.programmer.contracts import (
    API_DESCRIPTION,
    EQUATIONS_CONTRACT,
    OUTPUT_CONTRACT,
    PROMPT_VERSION,
)
from agents.requirements.schema import DataCenterSpec

_PROMPTS_PATH = Path(__file__).with_name("prompts.yaml")
MAX_FAILURE_LOG_CHARS = 4_000
MAX_FAILED_SOURCE_CHARS = 12_000


def load_prompt_templates(path: Path | None = None) -> dict[str, str]:
    prompt_path = path or _PROMPTS_PATH
    raw = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid prompts file: {prompt_path}")
    return {str(key): str(value) for key, value in raw.items()}


def build_programmer_prompt(
    spec: DataCenterSpec,
    *,
    previous_metadata: dict[str, Any] | None = None,
    previous_failure: dict[str, Any] | None = None,
    api_description: str | None = None,
    prompt_version: str = PROMPT_VERSION,
    templates: dict[str, str] | None = None,
) -> str:
    """Return the complete LLM context for one program generation."""
    prompts = templates or load_prompt_templates()
    spec_json = json.dumps(spec.model_dump(mode="json"), sort_keys=True, indent=2)
    sections = [
        prompts["system_instructions"].strip(),
        f"### PROMPT VERSION\n{prompt_version}",
        "### CODE GENERATION CONTRACT\n" + EQUATIONS_CONTRACT.strip(),
        "### AVAILABLE ELECTRICAL-MODEL APIS\n"
        + (api_description or API_DESCRIPTION).strip(),
        "### VALIDATED DATACENTERSPEC\n" + spec_json,
        "### OUTPUT REQUIREMENTS\n" + OUTPUT_CONTRACT.strip(),
        "### CODING CONSTRAINTS\n"
        "Use only the validated specification values. Do not change them.",
    ]
    if previous_metadata:
        sections.append(
            "### PREVIOUS GENERATION METADATA\n"
            + json.dumps(previous_metadata, sort_keys=True, indent=2)
        )
    if previous_failure:
        sections.append(_previous_failure_section(previous_failure))
    return "\n\n".join(sections)


def _previous_failure_section(failure: dict[str, Any]) -> str:
    """Tell the Programmer exactly how its last attempt failed when it was run."""
    reasons = [str(item) for item in failure.get("reasons") or []]
    stderr = _tail(str(failure.get("program_stderr") or ""), MAX_FAILURE_LOG_CHARS)
    source = str(failure.get("source_code") or "")
    lines = [
        "### PREVIOUS ATTEMPT FAILED WHEN EXECUTED",
        "Your previous program was run with the CodeExecutor command and failed.",
        "Write a corrected program. Do not return the same code again.",
        "For a power, unit, or scale mismatch, keep the workload generator and "
        "return build_agent_profile(spec, utilization) unchanged. Do not rescale "
        "the failed output, clamp IT/total power, or change the specification.",
        f"status: {failure.get('status', 'unknown')}",
    ]
    if reasons:
        lines.append("reasons:\n" + "\n".join(f"- {item}" for item in reasons))
    if stderr.strip():
        lines.append("stderr (tail):\n" + stderr)
    if source.strip():
        lines.append(
            "previous source (for reference, it is wrong):\n"
            + _head(source, MAX_FAILED_SOURCE_CHARS)
        )
    return "\n".join(lines)


def _tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return "...[truncated]...\n" + text[-max_chars:]


def _head(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]..."
