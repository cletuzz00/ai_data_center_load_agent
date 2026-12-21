"""Build a reproducible PCoder prompt."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from agents.analyzer.models import AnalysisResult
from agents.pcoder.models import PROMPT_VERSION
from agents.programmer.contracts import (
    API_DESCRIPTION,
    EQUATIONS_CONTRACT,
    OUTPUT_CONTRACT,
    REQUIRED_COLUMNS,
    REQUIRED_ENTRYPOINT,
)
from agents.requirements.schema import DataCenterSpec

_PROMPTS_PATH = Path(__file__).with_name("prompts.yaml")
DEFAULT_MAX_SOURCE_CHARS = 40_000


def load_prompt_templates(path: Path | None = None) -> dict[str, str]:
    prompt_path = path or _PROMPTS_PATH
    raw = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid prompts file: {prompt_path}")
    return {str(key): str(value) for key, value in raw.items()}


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _truncate(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    head = max_chars // 2
    tail = max_chars - head - 80
    omitted = len(text) - head - max(tail, 0)
    body = (
        text[:head]
        + f"\n\n... [TRUNCATED {omitted} chars] ...\n\n"
        + (text[-tail:] if tail > 0 else "")
    )
    return body, True


def build_pcoder_prompt(
    spec: DataCenterSpec,
    source_candidate: str,
    analysis: AnalysisResult,
    *,
    prompt_version: str = PROMPT_VERSION,
    templates: dict[str, str] | None = None,
    max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS,
    force_mutation: bool = False,
    variant_mode: bool = False,
    attempt_history: list[dict] | None = None,
) -> str:
    prompts = templates or load_prompt_templates()
    source_text, truncated = _truncate(source_candidate, max_source_chars)
    model_contract = "\n\n".join(
        [
            EQUATIONS_CONTRACT.strip(),
            API_DESCRIPTION.strip(),
            OUTPUT_CONTRACT.strip(),
        ]
    )
    analysis_summary = {
        "analysis_id": analysis.analysis_id,
        "candidate_state": analysis.candidate_state,
        "recommended_next_action": analysis.recommended_next_action,
        "explanation": analysis.explanation,
    }
    root_causes = [
        {
            "id": rc.id,
            "category": rc.category,
            "severity": rc.severity,
            "description": rc.description,
            "evidence": rc.evidence,
            "related_violation_codes": rc.related_violation_codes,
        }
        for rc in analysis.root_causes
    ]
    actions = [
        {
            "id": a.id,
            "priority": a.priority,
            "category": a.category,
            "target_location": a.target_location,
            "description": a.description,
            "rationale": a.rationale,
            "addresses_root_causes": a.addresses_root_causes,
            "required_constraints": a.required_constraints,
            "expected_effect": a.expected_effect,
            "verification": a.verification,
        }
        for a in analysis.improvement_actions
    ]
    preserve = [
        {"id": c.id, "description": c.description, "evidence_source": c.evidence_source}
        for c in analysis.constraints_to_preserve
    ]
    trunc = (
        "CURRENT CANDIDATE was TRUNCATED for context limits."
        if truncated
        else "(full candidate included within limits)"
    )
    sections = [
        "### PCODER ROLE\n" + prompts["system_instructions"].strip(),
        f"### PROMPT VERSION\n{prompt_version}",
        "### DATACENTER SPEC\n"
        + json.dumps(spec.model_dump(mode="json"), sort_keys=True, indent=2),
        "### MODEL CONTRACT\n" + model_contract,
        "### CONTEXT TRUNCATION\n" + trunc,
        "### CURRENT CANDIDATE\n" + source_text,
        "### ANALYSIS SUMMARY\n"
        + json.dumps(analysis_summary, sort_keys=True, indent=2),
        "### ROOT CAUSES\n" + json.dumps(root_causes, sort_keys=True, indent=2),
        "### REQUIRED IMPROVEMENT ACTIONS\n"
        + json.dumps(actions, sort_keys=True, indent=2),
        "### CONSTRAINTS TO PRESERVE\n"
        + json.dumps(preserve, sort_keys=True, indent=2),
        "### DO NOT CHANGE\n"
        + json.dumps(analysis.do_not_change, sort_keys=True, indent=2),
        "### FORBIDDEN CHANGES\n" + prompts["forbidden_changes"].strip(),
        "### EXPECTED PROGRAM INTERFACE\n"
        + f"Entrypoint: {REQUIRED_ENTRYPOINT}\n"
        + "Columns: "
        + ", ".join(REQUIRED_COLUMNS),
        "### EXPECTED STRUCTURED RESPONSE\n" + prompts["expected_response"].strip(),
    ]
    if attempt_history:
        sections.insert(
            3,
            "### ATTEMPT HISTORY\n"
            "Prior candidates already tried. Do not repeat the same approach.\n"
            + json.dumps(attempt_history, sort_keys=True, indent=2),
        )
    if variant_mode:
        sections.insert(
            3,
            "### VARIANT MODE\n"
            "A valid candidate already exists. Produce a DIFFERENT valid workload "
            "realisation (change the utilization dynamics) while preserving the "
            "specified seed, trusted profile builder, and public interface. "
            "The load profile must not be identical to a prior valid profile.",
        )
    elif force_mutation:
        sections.insert(
            3,
            "### FORCE MUTATION\n"
            "Previous candidate was a duplicate. You MUST change the generative "
            "workload process (e.g. utilization dynamics) so the output hash "
            "differs while preserving the specified seed and trusted profile builder.",
        )
    return "\n\n".join(sections)
