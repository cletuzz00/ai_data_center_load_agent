"""Build a reproducible Summarizer prompt from SummaryContext only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from agents.summarizer.models import PROMPT_VERSION, SummaryContext

_PROMPTS_PATH = Path(__file__).with_name("prompts.yaml")


def load_prompt_templates(path: Path | None = None) -> dict[str, str]:
    prompt_path = path or _PROMPTS_PATH
    raw = yaml.safe_load(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid prompts file: {prompt_path}")
    return {str(key): str(value) for key, value in raw.items()}


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def build_summarizer_prompt(
    context: SummaryContext,
    *,
    prompt_version: str = PROMPT_VERSION,
    templates: dict[str, str] | None = None,
) -> str:
    prompts = templates or load_prompt_templates()
    facts = context.model_dump(mode="json")
    # Keep prompt bounded: drop nested empty lists that add noise.
    sections = [
        "### SUMMARIZER ROLE\n" + prompts["system_instructions"].strip(),
        f"### PROMPT VERSION\n{prompt_version}",
        "### CANONICAL SPECIFICATION SUMMARY\n"
        + json.dumps(facts["specification_summary"], sort_keys=True, indent=2),
        "### OPTIMIZATION FACTS\n"
        + json.dumps(
            {
                "strategy": context.optimization_strategy,
                "stop_reason": context.optimization_stop_reason,
                "candidates_generated": context.candidates_generated,
                "candidates_evaluated": context.candidates_evaluated,
                "valid_candidates": context.valid_candidates,
                "failed_candidates": context.failed_candidates,
                "generated_candidate_ids": context.generated_candidate_ids,
                "lineage": context.lineage,
            },
            sort_keys=True,
            indent=2,
        ),
        "### CANDIDATE HISTORY\n"
        + json.dumps(context.comparison_snapshot, sort_keys=True, indent=2),
        "### SELECTION RESULT\n"
        + json.dumps(
            {
                "selection_status": context.selection_status,
                "selected_candidate_id": context.selected_candidate_id,
                "selected_candidate_hash": context.selected_candidate_hash,
                "selection_reason": context.selection_reason,
                "best_diagnostic_candidate_id": context.best_diagnostic_candidate_id,
            },
            sort_keys=True,
            indent=2,
        ),
        "### SOFTWARE TEST RESULT\n"
        + json.dumps(
            {
                "execution_status": context.execution_status,
                "tests_passed": context.tests_passed,
                "tests_failed": context.tests_failed,
                "execution_id": context.execution_id,
            },
            sort_keys=True,
            indent=2,
        ),
        "### ELECTRICAL VALIDATION RESULT\n"
        + json.dumps(
            {
                "engineering_validation_status": context.engineering_validation_status,
                "deterministic_validation_passed": context.deterministic_validation_passed,
                "electrical_score": context.electrical_score,
                "validation_id": context.validation_id,
                "blocking_violations": context.blocking_violations,
            },
            sort_keys=True,
            indent=2,
        ),
        "### IMPORTANT METRICS\n"
        + json.dumps(
            [m.model_dump(mode="json") for m in context.important_metrics],
            sort_keys=True,
            indent=2,
        ),
        "### JUDGE FINDINGS\n"
        + json.dumps(
            {
                "judge_verdict": context.judge_verdict,
                "findings": context.judge_findings,
            },
            sort_keys=True,
            indent=2,
        ),
        "### WARNINGS\n" + json.dumps(context.important_warnings, indent=2),
        "### ASSUMPTIONS\n"
        + "Use only the canonical facts above. Do not invent missing values.",
        "### LIMITATIONS\n"
        + "If no eligible candidate was selected, state that clearly. "
        "Do not present an invalid candidate as the final validated model.",
        "### EXPECTED STRUCTURED RESPONSE\n" + prompts["expected_response"].strip(),
    ]
    return "\n\n".join(sections)
