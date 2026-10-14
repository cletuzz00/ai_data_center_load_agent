"""Normalize common LLM Designer JSON shapes into DesignerGeneration."""

from __future__ import annotations

import re
from typing import Any, get_args

from agents.designer.models import TestCategory, TestPlan

_ALLOWED_CATEGORIES = frozenset(get_args(TestCategory))

# Category keys models often emit as free-text fields instead of a tests[].
_CATEGORY_KEYS = _ALLOWED_CATEGORIES

_BOUNDS_HINT = re.compile(
    r"("
    r"bound"
    r"|gpu_utilization"
    r"|gpu_power"
    r"|gpu_idle"
    r"|gpu_max"
    r"|0\s*<=\s*.*util"
    r"|util\w*\s*(in|within)\s*\[?\s*0"
    r")",
    re.IGNORECASE,
)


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


def remap_bounds_categories_in_plan(plan: TestPlan) -> TestPlan:
    """Reclassify bounds-like tests mistagged as output_contract."""
    if not plan.tests:
        return plan
    remapped = []
    changed = False
    for case in plan.tests:
        if case.category == "output_contract" and _looks_like_bounds_text(
            case.id, case.name, case.purpose, case.expected_behavior
        ):
            remapped.append(case.model_copy(update={"category": "bounds"}))
            changed = True
        else:
            remapped.append(case)
    if not changed:
        return plan
    return plan.model_copy(update={"tests": remapped})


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

    raw_tests = normalized.get("tests")
    if isinstance(raw_tests, list):
        normalized["tests"] = [_remap_bounds_test_dict(item) for item in raw_tests]

    if not normalized.get("baseline_generation_id"):
        normalized["baseline_generation_id"] = "pending"
    if not normalized.get("spec_hash"):
        normalized["spec_hash"] = "pending"
    if "tests" not in normalized or not isinstance(normalized["tests"], list):
        normalized["tests"] = []
    return normalized


def _remap_bounds_test_dict(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    category = item.get("category")
    if category != "output_contract":
        return item
    if not _looks_like_bounds_text(
        item.get("id"),
        item.get("name"),
        item.get("purpose"),
        item.get("expected_behavior"),
    ):
        return item
    out = dict(item)
    out["category"] = "bounds"
    return out


def _looks_like_bounds_text(*parts: Any) -> bool:
    text = " ".join(str(part) for part in parts if part is not None)
    return bool(_BOUNDS_HINT.search(text))
