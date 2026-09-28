"""Deterministic 0–100 engineering score. No LLM."""

from __future__ import annotations

from engine.validation.models import CheckResult
from engine.validation.policy import SCORE_CATEGORIES


def compute_score(check_results: list[CheckResult]) -> float:
    """All-or-nothing per category. Skipped ramp_rate (no constraint) earns full points."""
    by_name = {result.check_name: result for result in check_results}
    total = 0.0
    for _category, (check_names, points) in SCORE_CATEGORIES.items():
        if all(_category_ok(by_name.get(name), name) for name in check_names):
            total += points
    return float(total)


def _category_ok(result: CheckResult | None, name: str) -> bool:
    if result is None:
        return False
    # Skipped detailed/optional checks (no constraint or columns absent) earn points.
    if result.skipped:
        return True
    return result.passed
