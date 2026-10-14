"""Build a reproducible Designer Agent prompt."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from agents.designer.contracts import MODEL_CONTRACT, PROMPT_VERSION, REQUIRED_TEST_FILES
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec

_PROMPTS_PATH = Path(__file__).with_name("prompts.yaml")


def load_prompt_templates(path: Path | None = None) -> dict[str, str]:
    prompt_path = path or _PROMPTS_PATH
    raw = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid prompts file: {prompt_path}")
    return {str(key): str(value) for key, value in raw.items()}


def build_designer_prompt(
    spec: DataCenterSpec,
    programmer_result: ProgrammerResult,
    baseline_source: str,
    *,
    prompt_version: str = PROMPT_VERSION,
    templates: dict[str, str] | None = None,
    prior_errors: list[str] | None = None,
) -> str:
    prompts = templates or load_prompt_templates()
    metadata = {
        "generation_id": programmer_result.generation_id,
        "spec_hash": programmer_result.generation_metadata.get("spec_hash"),
        "status": programmer_result.status,
        "entrypoint": programmer_result.entrypoint,
    }
    sections = [
        prompts["system_instructions"].strip(),
        f"### PROMPT VERSION\n{prompt_version}",
        "### CANONICAL MODEL CONTRACT\n" + MODEL_CONTRACT,
        "### VALIDATED DATACENTERSPEC\n"
        + json.dumps(spec.model_dump(mode="json"), sort_keys=True, indent=2),
        "### PROGRAMMER RESULT METADATA\n"
        + json.dumps(metadata, sort_keys=True, indent=2),
        "### BASELINE.PY\n" + baseline_source,
        "### REQUIRED TEST FILES\n" + "\n".join(f"- {name}" for name in REQUIRED_TEST_FILES),
        "### TEST OUTPUT CONTRACT\n"
        "Write pytest files that load spec.json into DataCenterSpec via "
        "model_validate_json. Call generate_load_profile(data_center_spec) only — "
        "never pass a dict. Do not hard-code conflicting values.",
    ]
    if prior_errors:
        bullet_list = "\n".join(f"- {error}" for error in prior_errors)
        sections.append(
            "### PREVIOUS DESIGN FAILURES\n"
            "The previous design attempt failed validation. Fix every issue below.\n"
            f"{bullet_list}"
        )
    return "\n\n".join(sections)
