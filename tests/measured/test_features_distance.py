"""Feature extraction and realism distance tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.measured.distance import realism_distance
from engine.measured.features import extract_features
from engine.measured.loader import load_measured_profile


def _canonical_frame(*, n: int = 20, peak: float = 10.0) -> pd.DataFrame:
    time_s = np.arange(n, dtype=float) * 60.0
    # Gentle sine so ramps are finite and autocorr is defined.
    total = peak * (0.7 + 0.3 * np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False)))
    it = total / 1.2
    cooling = (total - it) * 0.85
    aux = (total - it) * 0.15
    return pd.DataFrame(
        {
            "time_seconds": time_s,
            "total_power_mw": total,
            "it_power_mw": it,
            "cooling_power_mw": cooling,
            "auxiliary_power_mw": aux,
        }
    )


def test_extract_features_stable_on_fixture() -> None:
    features = extract_features(_canonical_frame())
    assert features.feature_version == "measured_features_v1"
    assert features.n_samples == 20
    assert features.timestep_seconds == pytest.approx(60.0)
    assert features.max_total_mw == pytest.approx(features.p99_total_mw, rel=0.2)
    assert 0.0 < features.load_factor <= 1.0
    assert features.pue_proxy == pytest.approx(1.2, rel=1e-6)
    assert len(features.normalized_power_histogram) == 10
    assert sum(features.normalized_power_histogram) == pytest.approx(1.0)
    assert features.peak_ramp_mw_per_min is not None
    assert features.lag1_autocorr is not None


def test_distance_zero_against_self() -> None:
    features = extract_features(_canonical_frame())
    score = realism_distance(features, features, reference_role="holdout")
    assert score.realism_distance == pytest.approx(0.0, abs=1e-12)
    assert all(
        c.relative_error == pytest.approx(0.0, abs=1e-12)
        for c in score.components
        if c.included
    )


def test_distance_positive_when_scaled(tmp_path: Path) -> None:
    base = _canonical_frame()
    scaled = base.copy()
    scaled["total_power_mw"] = scaled["total_power_mw"] * 1.5
    scaled["it_power_mw"] = scaled["it_power_mw"] * 1.5
    scaled["cooling_power_mw"] = scaled["cooling_power_mw"] * 1.5
    scaled["auxiliary_power_mw"] = scaled["auxiliary_power_mw"] * 1.5
    path = tmp_path / "scaled.csv"
    scaled.to_csv(path, index=False)
    loaded = load_measured_profile(path, format="canonical_v1")
    score = realism_distance(
        extract_features(loaded),
        extract_features(base),
        reference_role="train",
    )
    assert score.realism_distance > 0.0
