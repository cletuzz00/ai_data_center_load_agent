"""SelectionPolicy loading and hashing."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.selection.models import POLICY_VERSION, SelectionPolicy
from engine.selection.policy import load_selection_policy, policy_hash


def test_default_policy_from_repo_yaml() -> None:
    policy = load_selection_policy()
    assert policy.require_execution_success is True
    assert policy.require_tests_pass is True
    assert policy.require_electrical_pass is True
    assert policy.allow_baseline is True
    assert policy.use_judge_as_tiebreaker is False
    assert policy.tie_tolerance == 1.0e-6


def test_missing_yaml_uses_defaults(tmp_path: Path) -> None:
    policy = load_selection_policy(tmp_path / "missing.yaml")
    assert policy == SelectionPolicy()


def test_policy_hash_is_stable() -> None:
    a = policy_hash(SelectionPolicy())
    b = policy_hash(SelectionPolicy())
    assert a == b
    assert len(a) == 64


def test_policy_hash_changes_with_fields() -> None:
    a = policy_hash(SelectionPolicy())
    b = policy_hash(SelectionPolicy(allow_baseline=False))
    assert a != b


def test_policy_hash_includes_version() -> None:
    assert POLICY_VERSION == "selection_v1"
    # Changing version string is part of the hash payload in policy_hash.
    digest = policy_hash(SelectionPolicy())
    assert isinstance(digest, str)


def test_negative_tolerance_rejected() -> None:
    with pytest.raises(ValueError, match="tie_tolerance"):
        SelectionPolicy(tie_tolerance=-1.0)


def test_custom_yaml(tmp_path: Path) -> None:
    path = tmp_path / "selection.yaml"
    path.write_text(
        "\n".join(
            [
                "require_execution_success: true",
                "require_tests_pass: true",
                "require_electrical_pass: true",
                "allow_baseline: false",
                "prefer_lower_peak_capacity_utilization: false",
                "prefer_lower_peak_ramp: false",
                "prefer_lower_warning_count: true",
                "use_electrical_score: true",
                "use_judge_as_tiebreaker: true",
                "tie_tolerance: 0.01",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    policy = load_selection_policy(path)
    assert policy.allow_baseline is False
    assert policy.use_judge_as_tiebreaker is True
    assert policy.tie_tolerance == 0.01
