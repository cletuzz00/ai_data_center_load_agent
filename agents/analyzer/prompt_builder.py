"""Build a reproducible Analyzer Agent prompt."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from agents.analyzer.context_builder import AnalyzerContext
from agents.analyzer.models import PROMPT_VERSION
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


def build_analyzer_prompt(
    context: AnalyzerContext,
    *,
    prompt_version: str = PROMPT_VERSION,
    templates: dict[str, str] | None = None,
) -> str:
    prompts = templates or load_prompt_templates()
    trunc_notes = []
    if context.source_truncated:
        trunc_notes.append("candidate source was TRUNCATED for context limits.")
    if context.logs_truncated:
        trunc_notes.append("execution/test log excerpts were TRUNCATED.")
    trunc_block = (
        "\n".join(f"- {n}" for n in trunc_notes)
        if trunc_notes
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
        "### ANALYZER ROLE\n" + prompts["system_instructions"].strip(),
        f"### PROMPT VERSION\n{prompt_version}",
        "### EVIDENCE AUTHORITY\n" + prompts["evidence_authority"].strip(),
        "### CONTEXT TRUNCATION\n" + trunc_block,
        "### DATACENTER SPEC\n" + context.spec_json,
        f"### CANDIDATE STATE\n{context.candidate_state}",
        "### CANONICAL MODEL CONTRACT\n" + model_contract,
        "### CANDIDATE SOURCE\n" + context.candidate_source,
        "### EXECUTION SUMMARY\n" + context.execution_summary,
        "### TEST FAILURE SUMMARY\n" + context.test_summary,
        "### ELECTRICAL VALIDATION\n" + context.electrical_summary,
        "### PLAUSIBILITY REPAIR HINTS\n"
        "If plausibility_repair_hints appear in ELECTRICAL VALIDATION, use those "
        "numeric targets when writing improvement_actions. Do not change validator "
        "thresholds.",
        "### MEASURED REALISM (holdout series + features)\n"
        + context.measured_summary,
        "### JUDGE ASSESSMENT\n" + context.judge_summary,
        "### CURRENTLY PASSING BEHAVIOR\n" + context.passing_behavior,
        "### CONSTRAINTS TO PRESERVE\n"
        "Identify passing equations, schema, determinism, and interface constraints. "
        "List them in constraints_to_preserve / do_not_change.",
        "### FORBIDDEN OPTIMIZATION STRATEGIES\n"
        "Do not recommend gaming the validator, deleting tests, changing DataCenterSpec, "
        "editing ElectricalValidator, hard-coding answers, or blindly clamping facility "
        "power to site capacity.",
        "### EXPECTED STRUCTURED RESPONSE\n" + prompts["expected_response"].strip(),
    ]
    return "\n\n".join(sections)
