"""Optimization YAML config defaults."""

from __future__ import annotations

from engine.optimization.config import load_optimization_config


def test_default_yaml_stops_when_valid_candidate_found() -> None:
    cfg = load_optimization_config()
    assert cfg.stop_when_valid is True
    assert cfg.max_iterations == 3
    assert cfg.max_consecutive_failures == 3
