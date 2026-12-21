"""Measured realism validator and series-compare tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.requirements.schema import DataCenterSpec
from engine.measured.models import MeasuredValidationConfig
from engine.measured.series_compare import compare_normalized_series, select_holdout_window
from engine.measured.validator import MeasuredRealismValidator, load_reference_spec


def _frontier_fixture(path: Path) -> Path:
    rows = []
    # Train: Jan–Sep, holdout: Oct–Dec; 600 s spacing within days.
    stamps = [
        ("2023-01-01 0:00", 11.0),
        ("2023-01-01 0:10", 11.2),
        ("2023-01-01 0:20", 11.4),
        ("2023-09-30 0:00", 12.0),
        ("2023-10-01 0:00", 14.0),
        ("2023-10-01 0:10", 14.2),
        ("2023-10-01 0:20", 14.4),
        ("2023-10-01 0:30", 14.1),
        ("2023-12-31 0:00", 15.0),
    ]
    for stamp, total in stamps:
        rows.append(
            {
                "Date/Time": stamp,
                "Overall_WasteHeat": 1.0,
                "Frontier Compute Power": total - 1.0,
                "Frontier Facility accessory Power": 0.5,
                "Frontier Total Power": total,
                "Power Usage Effectiveness?": 1.05,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _manifest(tmp_path: Path, csv_path: Path) -> Path:
    path = tmp_path / "manifest.yaml"
    path.write_text(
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
    return path


def test_select_holdout_window_duration() -> None:
    frame = pd.DataFrame(
        {
            "time_seconds": np.arange(0, 6000, 600, dtype=float),
            "total_power_mw": np.linspace(10, 15, 10),
        }
    )
    window, start, end = select_holdout_window(
        frame, duration_seconds=1200.0, timestep_seconds=600.0, seed=1
    )
    assert len(window) == 3
    assert window["time_seconds"].iloc[0] == pytest.approx(0.0)
    assert end >= start


def test_compare_normalized_identical_shape() -> None:
    t = np.arange(0, 1800, 600, dtype=float)
    base = pd.DataFrame({"time_seconds": t, "total_power_mw": [10.0, 12.0, 11.0]})
    scaled = base.copy()
    scaled["total_power_mw"] = scaled["total_power_mw"] * 5.0
    metrics = compare_normalized_series(scaled, base)
    assert metrics.normalized_rmse == pytest.approx(0.0, abs=1e-9)
    assert metrics.pearson_correlation == pytest.approx(1.0, abs=1e-9)


def test_scale_aware_skips_absolute_mw(tmp_path: Path) -> None:
    csv_path = _frontier_fixture(tmp_path / "f.csv")
    manifest = _manifest(tmp_path, csv_path)
    # Candidate shaped like holdout but at 100 MW site scale.
    profile = pd.DataFrame(
        {
            "time_seconds": [0.0, 600.0, 1200.0],
            "total_power_mw": [70.0, 71.0, 72.0],
            "it_power_mw": [66.0, 67.0, 68.0],
            "cooling_power_mw": [3.0, 3.0, 3.0],
            "auxiliary_power_mw": [1.0, 1.0, 1.0],
        }
    )
    path = tmp_path / "cand.csv"
    profile.to_csv(path, index=False)
    validator = MeasuredRealismValidator(
        csv_path,
        manifest,
        config=MeasuredValidationConfig(
            max_realism_distance=5.0,
            max_normalized_rmse=2.0,
            min_pearson_correlation=-1.0,
            reference_capacity_mw=29.0,
            absolute_mw_capacity_ratio=2.0,
            enable_absolute_mw_gate=True,
            blocking=True,
        ),
    )
    far = validator.validate(
        path, spec=DataCenterSpec(site_capacity_mw=100.0), candidate_label="far"
    )
    assert far.absolute_mw_gated is False
    assert far.scale_ratio == pytest.approx(100.0 / 29.0)
    names = {
        c.name: c.included
        for c in (far.realism_score.components if far.realism_score else [])
    }
    assert names.get("mean_total_mw") is False
    assert names.get("load_factor") is True

    near = validator.validate(
        path, spec=DataCenterSpec(site_capacity_mw=29.0), candidate_label="near"
    )
    assert near.absolute_mw_gated is True


def test_blocking_fail_sets_code(tmp_path: Path) -> None:
    csv_path = _frontier_fixture(tmp_path / "f.csv")
    manifest = _manifest(tmp_path, csv_path)
    # Extremely flat high-frequency noise after downsample still fails distance
    # when thresholds are tight and absolute MW gated.
    profile = pd.DataFrame(
        {
            "time_seconds": np.arange(0, 1800, 1, dtype=float),
            "total_power_mw": 200.0 + np.sin(np.arange(0, 1800) / 3.0),
            "it_power_mw": 150.0 + np.sin(np.arange(0, 1800) / 3.0),
        }
    )
    path = tmp_path / "bad.csv"
    profile.to_csv(path, index=False)
    validator = MeasuredRealismValidator(
        csv_path,
        manifest,
        config=MeasuredValidationConfig(
            max_realism_distance=0.01,
            max_normalized_rmse=0.01,
            min_pearson_correlation=0.99,
            enable_absolute_mw_gate=True,
            reference_capacity_mw=29.0,
            absolute_mw_capacity_ratio=2.0,
            # Fixture holdout scores at ~600s; a 30-min 1s candidate collapses
            # to a handful of points — lower the gate floor for this unit test.
            min_scored_samples_for_gate=3,
            blocking=True,
        ),
    )
    result = validator.validate(
        path,
        # Matching capacity + PUE makes the site comparable so the gate can block.
        spec=DataCenterSpec(site_capacity_mw=29.0, pue=1.05),
        candidate_label="bad",
    )
    assert result.comparable is True
    assert result.passed is False
    assert result.code == "MEASURED_REALISM_MISMATCH"
    assert result.repair_hints


def test_load_reference_spec() -> None:
    raw = load_reference_spec()
    assert raw["dataset_id"] == "frontier_2023"
    assert raw["number_of_nodes"] == 9408
    assert raw["gpus_per_node"] == 4
    assert raw["site_capacity_mw"] == 29.0
