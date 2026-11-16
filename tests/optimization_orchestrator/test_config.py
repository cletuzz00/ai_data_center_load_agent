"""Optimization YAML config defaults."""

from __future__ import annotations

from engine.optimization.config import load_optimization_config
from engine.optimization.models import OptimizationConfig


def test_default_yaml_collects_multiple_valid_candidates() -> None:
    cfg = load_optimization_config()
    assert cfg.min_valid_candidates == 5
    assert cfg.generate_variants is True
    assert cfg.max_iterations == 25
    assert cfg.max_consecutive_failures == 10
    assert cfg.max_consecutive_duplicates == 5
    assert cfg.stop_on_repeated_candidate is False
    assert cfg.resolved_judge_policy() == "always"


def test_legacy_stop_when_valid_maps_to_min_valid() -> None:
    assert OptimizationConfig.model_validate({"stop_when_valid": True}).min_valid_candidates == 1
    assert OptimizationConfig.model_validate({"stop_when_valid": False}).min_valid_candidates == 0
