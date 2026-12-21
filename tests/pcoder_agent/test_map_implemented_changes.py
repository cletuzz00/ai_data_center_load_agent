"""ImplementedChange mapping tolerates null Analyzer target_location."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from agents.analyzer.models import ImprovementAction
from agents.pcoder.agent import PCoderAgent, _map_implemented_changes
from agents.pcoder.models import ImplementedChange
from agents.pcoder.providers.mock import MockPCoderLLM
from agents.programmer.providers.mock import BASELINE_SOURCE
from tests.pcoder_agent.helpers import make_analysis, make_spec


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


def test_post_generation_mapping_error_is_soft_failure(tmp_path: Path) -> None:
    """Schema/mapping exceptions must not crash the opt loop."""
    spec = make_spec()
    analysis = make_analysis(spec)
    agent = PCoderAgent(
        llm=MockPCoderLLM(),
        runs_dir=str(tmp_path),
        run_id="pcoder-soft-fail",
        provider="mock",
        model_name="mock-pcoder",
    )

    def _boom(*_args, **_kwargs):
        # Recreate the original crash shape: None inside list[str].
        return [
            ImplementedChange(
                action_id="IA001",
                description="x",
                affected_locations=[None],  # type: ignore[list-item]
            )
        ]

    with patch("agents.pcoder.agent._map_implemented_changes", side_effect=_boom):
        # Direct call raises ValidationError; agent must catch and soft-fail.
        with pytest.raises(ValidationError):
            _boom(["IA001"], analysis.improvement_actions)
        result = agent.generate_improved_code(
            spec,
            BASELINE_SOURCE,
            analysis,
            source_candidate_id="baseline",
            programmer_generation_id="generation_001",
        )
    assert result.status == "generation_failed"
    assert result.error_reason is not None
    assert "post-generation mapping error" in result.error_reason
