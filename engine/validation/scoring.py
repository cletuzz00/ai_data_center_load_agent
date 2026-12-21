"""Deterministic 0–100 engineering score. No LLM."""

from __future__ import annotations

from engine.validation.models import CheckResult
from engine.validation.policy import SCORE_CATEGORIES

# Checks that are legitimately optional when the spec/columns omit them.
# They earn points when skipped so a complete primary profile is not penalized
# for absent optional constraints. Equation checks (gpu/node/it) do NOT belong
# here — missing those columns is a failure to earn those points.
_OPTIONAL_WHEN_SKIPPED = frozenset({"ramp_rate", "power_factor", "reactive_power"})


def compute_score(check_results: list[CheckResult]) -> float:
    """All-or-nothing per category. Skipped equation checks earn zero."""
    by_name = {result.check_name: result for result in check_results}
    total = 0.0
    for _category, (check_names, points) in SCORE_CATEGORIES.items():
        if all(_category_ok(by_name.get(name), name) for name in check_names):
            total += points
    return float(total)


def _category_ok(result: CheckResult | None, name: str) -> bool:
    if result is None:
        return False
    if result.skipped:
        return name in _OPTIONAL_WHEN_SKIPPED
    return result.passed
