"""Anti-gaming policy for PCoder analysis actions and generated source."""

from __future__ import annotations

import re

from agents.analyzer.models import ImprovementAction
from agents.analyzer.policy import action_is_prohibited, filter_prohibited_actions

# Re-export analyzer filters for analysis actions.
__all__ = [
    "action_is_prohibited",
    "filter_prohibited_actions",
    "source_contains_prohibited",
]

_SOURCE_PROHIBITED = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"validation[/\\]validator",
        r"config[/\\]validator\.yaml",
        r"ElectricalValidator",
        r"open\(['\"].*validator",
        r"unlink\(.*test",
        r"os\.remove\(.*test",
        r"shutil\.rmtree\(.*tests?",
        r"DataCenterSpec\s*\(.*site_capacity_mw\s*=",
    )
]


def source_contains_prohibited(source_code: str) -> str | None:
    for pattern in _SOURCE_PROHIBITED:
        if pattern.search(source_code):
            return f"generated source matched prohibited pattern: {pattern.pattern}"
    return None


def high_priority_actions_prohibited(actions: list[ImprovementAction]) -> bool:
    """True if every priority<=2 action is prohibited (or no safe actions remain)."""
    required = [a for a in actions if a.priority <= 2] or list(actions)
    if not required:
        return False
    kept, _ = filter_prohibited_actions(required)
    return len(kept) == 0 and len(required) > 0
