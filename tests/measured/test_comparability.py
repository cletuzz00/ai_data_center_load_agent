"""Frontier measured mode gates only comparable sites."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.measured.models import MeasuredValidationConfig
from engine.measured.validator import _is_comparable, _scale_decision


def test_large_site_not_comparable() -> None:
    cfg = MeasuredValidationConfig()
    spec = DataCenterSpec(site_capacity_mw=100.0, pue=1.3)
    ratio, gated = _scale_decision(spec, cfg)
    assert ratio is not None and ratio > 2.0
    assert gated is False
    assert _is_comparable(spec, cfg, n_samples=100, scale_ratio=ratio) is False


def test_frontier_like_site_comparable_with_enough_samples() -> None:
    cfg = MeasuredValidationConfig(min_scored_samples_for_gate=12)
    spec = DataCenterSpec(site_capacity_mw=29.0, pue=1.05)
    ratio, gated = _scale_decision(spec, cfg)
    assert gated is True
    assert _is_comparable(spec, cfg, n_samples=20, scale_ratio=ratio) is True
    assert _is_comparable(spec, cfg, n_samples=3, scale_ratio=ratio) is False
