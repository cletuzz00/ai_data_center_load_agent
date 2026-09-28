"""Build a reproducible Judge Agent prompt."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from agents.judge.context_builder import JudgeContext
from agents.judge.models import PROMPT_VERSION
from agents.programmer.contracts import API_DESCRIPTION, EQUATIONS_CONTRACT, OUTPUT_CONTRACT

_PROMPTS_PATH = Path(__file__).with_name("prompts.yaml")


def load_prompt_templates(path: Path | None = None) -> dict[str, str]:
    prompt_path = path or _PROMPTS_PATH
    raw = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid prompts file: {prompt_path}")
    return {str(key): str(value) for key, value in raw.items()}


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def build_judge_prompt(
    context: JudgeContext,
    *,
    prompt_version: str = PROMPT_VERSION,
    templates: dict[str, str] | None = None,
) -> str:
    prompts = templates or load_prompt_templates()
    truncation_notes = []
    if context.source_truncated:
        truncation_notes.append("baseline.py source was TRUNCATED for context limits.")
    if context.tests_truncated:
        truncation_notes.append("generated test excerpts were TRUNCATED or omitted.")
    if context.logs_truncated:
        truncation_notes.append("execution stdout/stderr excerpts were TRUNCATED.")
    trunc_block = (
        "\n".join(f"- {note}" for note in truncation_notes)
        if truncation_notes
        else "(none — full bounded context included)"
    )
    model_contract = "\n\n".join(
        [
            EQUATIONS_CONTRACT.strip(),
            API_DESCRIPTION.strip(),
            OUTPUT_CONTRACT.strip(),
        ]
    )
    sections = [
        "### SYSTEM ROLE\n" + prompts["system_instructions"].strip(),
        f"### PROMPT VERSION\n{prompt_version}",
        "### JUDGING RULES\n" + prompts["judging_rules"].strip(),
        "### EVIDENCE AUTHORITY\n"
        "DataCenterSpec > ExecutionResult > ElectricalValidationResult > "
        "model contract > baseline.py > TestPlan > metadata.",
        "### CONTEXT TRUNCATION\n" + trunc_block,
        "### CANONICAL DATACENTER SPEC\n" + context.spec_json,
        "### MODEL CONTRACT\n" + model_contract,
        "### BASELINE SOURCE\n" + context.baseline_source,
        "### TEST PLAN\n" + context.test_plan_summary,
        "### GENERATED TEST SUMMARY\n" + context.test_excerpts,
        "### EXECUTION RESULT\n" + context.execution_summary,
        "### ELECTRICAL VALIDATION RESULT\n" + context.electrical_summary,
        "### HARD GATE STATUS\n" + context.hard_gate_summary,
        "### EXPECTED STRUCTURED RESPONSE\n" + prompts["expected_response"].strip(),
    ]
    return "\n\n".join(sections)
