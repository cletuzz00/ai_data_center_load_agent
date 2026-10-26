"""ImplementedChange mapping tolerates null Analyzer target_location."""

from __future__ import annotations

from agents.analyzer.models import ImprovementAction
from agents.pcoder.agent import _map_implemented_changes


def test_map_implemented_changes_null_target_location() -> None:
    actions = [
        ImprovementAction(
            id="IA001",
            description="reshape workload",
            target_location=None,
            rationale="measured realism",
            expected_effect="pass holdout gate",
        )
    ]
    changes = _map_implemented_changes(["IA001"], actions)
    assert len(changes) == 1
    assert changes[0].action_id == "IA001"
    assert changes[0].affected_locations == []
