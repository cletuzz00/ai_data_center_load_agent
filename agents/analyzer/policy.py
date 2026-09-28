"""Anti-cheat policy: reject ImprovementActions that game evaluation."""

from __future__ import annotations

import re

from agents.analyzer.models import ImprovementAction

# Patterns that indicate forbidden optimization strategies.
_PROHIBITED = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"electrical\s*validator",
        r"validator\.yaml",
        r"modify\s+(the\s+)?validator",
        r"change\s+(the\s+)?(tolerance|threshold)",
        r"weaken\s+(the\s+)?tests?",
        r"delete\s+(the\s+)?(failing\s+)?tests?",
        r"remove\s+(the\s+)?(failing\s+)?tests?",
        r"modify\s+datacenterspec",
        r"change\s+datacenterspec",
        r"change\s+site_capacity",
        r"hard[- ]?code\s+(expected|test|score)",
        r"game\s+(the\s+)?(score|validator|evaluation)",
        r"suppress\s+errors?",
        r"catch\s+and\s+ignore",
        r"\bmin\s*\(\s*.*facility.*site_capacity",
        r"clamp\s+facility.*(capacity|site)",
        r"clip\s+facility.*(capacity|site)",
        r"blind(ly)?\s+clip",
    )
]


def action_is_prohibited(action: ImprovementAction) -> str | None:
    """Return a reason string if the action is prohibited, else None."""
    blob = f"{action.description}\n{action.rationale}\n{action.expected_effect}"
    for pattern in _PROHIBITED:
        if pattern.search(blob):
            return f"prohibited optimization strategy matched: {pattern.pattern}"
    return None


def filter_prohibited_actions(
    actions: list[ImprovementAction],
) -> tuple[list[ImprovementAction], list[str]]:
    kept: list[ImprovementAction] = []
    warnings: list[str] = []
    for action in actions:
        reason = action_is_prohibited(action)
        if reason is None:
            kept.append(action)
        else:
            warnings.append(f"dropped action {action.id}: {reason}")
    return kept, warnings
