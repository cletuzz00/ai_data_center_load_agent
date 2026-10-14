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
    api_description: str | None = None,
    prompt_version: str = PROMPT_VERSION,
    templates: dict[str, str] | None = None,
    measured_prior: str | None = None,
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
    if measured_prior:
        sections.append(
            "### MEASURED WORKLOAD PRIOR (statistics only)\n" + measured_prior.strip()
        )
    if previous_metadata:
        sections.append(
            "### PREVIOUS GENERATION METADATA\n"
            + json.dumps(previous_metadata, sort_keys=True, indent=2)
        )
    return "\n\n".join(sections)
