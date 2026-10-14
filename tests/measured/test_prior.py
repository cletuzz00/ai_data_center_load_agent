"""Measured prior summary helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.measured.features import extract_features
from engine.measured.loader import load_manifest
from engine.measured.prior import (
    build_measured_prior,
    format_prior_summary,
    load_train_features,
    prior_hash,
)
from shared.paths import repo_root


def _features() -> object:
    frame = pd.DataFrame(
        {
            "time_seconds": [0.0, 600.0, 1200.0, 1800.0],
            "total_power_mw": [10.0, 12.0, 11.0, 13.0],
            "it_power_mw": [9.0, 11.0, 10.0, 12.0],
            "cooling_power_mw": [0.8, 0.8, 0.8, 0.8],
            "auxiliary_power_mw": [0.2, 0.2, 0.2, 0.2],
        }
    )
    return extract_features(frame)


def test_format_prior_summary_has_stats_and_anti_copy() -> None:
    text = format_prior_summary(_features(), dataset_id="fixture")  # type: ignore[arg-type]
    assert "Do not embed, copy, interpolate" in text
    assert "peak (max)" in text
    assert "mean" in text
    assert "dataset_id: fixture" in text
    assert "normalized_power_histogram" not in text
    # No long raw series dump
    assert "[10.0, 12.0" not in text


def test_prior_hash_stable() -> None:
    text = format_prior_summary(_features())  # type: ignore[arg-type]
    assert prior_hash(text) == prior_hash(text)
    assert len(prior_hash(text)) == 64


def test_load_train_features_uses_train_only(tmp_path: Path) -> None:
    rows = []
    for month, total in ((1, 11.0), (2, 12.0), (10, 20.0), (11, 21.0)):
        rows.append(
            {
                "Date/Time": f"2023-{month:02d}-01 0:00",
                "Overall_WasteHeat": 1.0,
                "Frontier Compute Power": total - 1.0,
                "Frontier Facility accessory Power": 0.5,
                "Frontier Total Power": total,
                "Power Usage Effectiveness?": 1.05,
            }
        )
    csv_path = tmp_path / "frontier.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        "\n".join(
            [
                "dataset_id: fixture_frontier",
                f"source_csv: {csv_path}",
                "format: frontier_v1",
                "timestep_seconds: 600",
                "split:",
                "  strategy: chronological",
                '  train_end_exclusive: "2023-10-01T00:00:00"',
                "feature_version: measured_features_v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    features = load_train_features(csv_path, manifest_path)
    assert features.n_samples == 2
    assert features.max_total_mw == pytest.approx(12.0)


def test_build_measured_prior_frontier_smoke() -> None:
    root = repo_root()
    csv_path = root / "datasets" / "Frontier_Dataset.csv"
    manifest_path = root / "datasets" / "frontier" / "manifest.yaml"
    if not csv_path.is_file():
        pytest.skip("Frontier dataset missing")
    text, features, manifest = build_measured_prior(csv_path, load_manifest(manifest_path))
    assert manifest.dataset_id == "frontier_2023"
    assert features.n_samples > 30_000
    assert "Do not embed" in text
    assert str(features.max_total_mw)[:4] in text or f"{features.max_total_mw:.6g}" in text
