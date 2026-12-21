"""Normalize common LLM Designer JSON shapes into DesignerGeneration."""

from __future__ import annotations

import re
from typing import Any, get_args

from agents.designer.models import GeneratedTestFile, TestCategory, TestPlan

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

# Brittle exact-float64 checks on time_seconds reject valid int64 axes.
_BRITTLE_TIME_DTYPE = re.compile(
    r"(?:assert\s+)?"
    r"(?:"
    r"profile\.dtypes\[\s*[\"']time_seconds[\"']\s*\]"
    r"|"
    r"profile\[\s*[\"']time_seconds[\"']\s*\]\.dtype"
    r")"
    r"\s*==\s*"
    r"(?:np\.float64|numpy\.float64|float64|float)\b"
)

_SOFT_TIME_DTYPE = (
    'np.issubdtype(profile["time_seconds"].dtype, np.number)'
)
_NUMPY_IMPORT = re.compile(
    r"^\s*(?:import\s+numpy\s+as\s+np|from\s+numpy\s+import)\b",
    re.MULTILINE,
)


def soften_time_seconds_dtype_asserts(content: str) -> str:
    """Rewrite exact float64 dtype asserts on time_seconds to accept any numeric."""
    if not _BRITTLE_TIME_DTYPE.search(content):
        return content
    rewritten = _BRITTLE_TIME_DTYPE.sub(_SOFT_TIME_DTYPE, content)
    # Preserve leading assert when the original line used assert.
    # The regex may have consumed "assert "; re-add when the soft form is a bare expr.
    rewritten = re.sub(
        r"(?m)^(\s*)" + re.escape(_SOFT_TIME_DTYPE) + r"\s*$",
        r"\1assert " + _SOFT_TIME_DTYPE,
        rewritten,
    )
    if not _NUMPY_IMPORT.search(rewritten):
        rewritten = _ensure_numpy_import(rewritten)
    return rewritten


def soften_suite_time_dtype_asserts(
    files: list[GeneratedTestFile],
) -> list[GeneratedTestFile]:
    """Apply time_seconds dtype softening across a Designer file list."""
    return [
        item.model_copy(update={"content": soften_time_seconds_dtype_asserts(item.content)})
        if item.relative_path.endswith(".py")
        else item
        for item in files
    ]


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
            {
                "relative_path": str(path),
                "content": soften_time_seconds_dtype_asserts(str(content)),
            }
            for path, content in files.items()
        ]
    elif isinstance(files, list):
        softened: list[Any] = []
        for item in files:
            if isinstance(item, dict) and "content" in item:
                softened.append(
                    {
                        **item,
                        "content": soften_time_seconds_dtype_asserts(str(item["content"])),
                    }
                )
            else:
                softened.append(item)
        out["files"] = softened
    return out


def _ensure_numpy_import(content: str) -> str:
    lines = content.splitlines(keepends=True)
    insert_at = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("from __future__"):
            insert_at = i + 1
            continue
        if stripped.startswith(("import ", "from ")) or stripped == "":
            insert_at = i + 1
            continue
        break
    lines.insert(insert_at, "import numpy as np\n")
    if insert_at > 0 and lines[insert_at - 1].strip() != "":
        # Keep a blank line after imports when we interrupt non-import content.
        pass
    return "".join(lines)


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
