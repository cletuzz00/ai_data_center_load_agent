"""Normalize common LLM Designer JSON shapes into DesignerGeneration."""

from __future__ import annotations

from typing import Any, get_args

from agents.designer.models import TestCategory

_ALLOWED_CATEGORIES = frozenset(get_args(TestCategory))

# Category keys models often emit as free-text fields instead of a tests[].
_CATEGORY_KEYS = _ALLOWED_CATEGORIES


def normalize_designer_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Coerce common wrong LLM layouts into the DesignerGeneration schema.

    Observed failure: test_plan is a map of category -> prose string, missing
    baseline_generation_id, spec_hash, and tests[].
    """
    out = dict(payload)
    plan = out.get("test_plan")
    if isinstance(plan, dict):
        out["test_plan"] = _normalize_test_plan(plan)
    files = out.get("files")
    if files is None:
        out["files"] = []
    elif isinstance(files, dict):
        # {"tests/test_x.py": "code..."} -> list of {relative_path, content}
        out["files"] = [
            {"relative_path": str(path), "content": str(content)}
            for path, content in files.items()
        ]
    return out


def _normalize_test_plan(plan: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(plan)
    tests = normalized.get("tests")
    if not isinstance(tests, list) or not tests:
        coerced: list[dict[str, Any]] = []
        for key, value in plan.items():
            if key not in _CATEGORY_KEYS:
                continue
            category = key if key in _ALLOWED_CATEGORIES else "specification"
            purpose = value if isinstance(value, str) else str(value)
            coerced.append(
                {
                    "id": f"tc-{key}",
                    "name": f"{key}_checks",
                    "category": category,
                    "purpose": purpose,
                    "inputs": {},
                    "expected_behavior": purpose,
                    "blocking": True,
                    "source_requirement": key,
                }
            )
            normalized.pop(key, None)
        if coerced:
            normalized["tests"] = coerced

    if not normalized.get("baseline_generation_id"):
        normalized["baseline_generation_id"] = "pending"
    if not normalized.get("spec_hash"):
        normalized["spec_hash"] = "pending"
    if "tests" not in normalized or not isinstance(normalized["tests"], list):
        normalized["tests"] = []
    return normalized
