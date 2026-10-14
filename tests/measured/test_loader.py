"""Measured dataset loader tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from engine.measured.loader import (
    load_manifest,
    load_measured_profile,
    observed_timestep_seconds,
    sha256_file,
)
from shared.paths import repo_root


def _write_frontier_fixture(path: Path) -> Path:
    rows = [
        {
            "Date/Time": "2023-01-01 0:00",
            "Overall-average Coolant Return Temp": "bad-string",
            "Overall_WasteHeat": 1.0,
            "Frontier Compute Power": 10.0,
            "Frontier Facility accessory Power": 0.5,
            "Frontier Total Power": 11.0,
            "Power Usage Effectiveness?": 1.1,
        },
        {
            "Date/Time": "2023-01-01 0:10",
            "Overall-average Coolant Return Temp": "also-bad",
            "Overall_WasteHeat": 1.2,
            "Frontier Compute Power": 10.5,
            "Frontier Facility accessory Power": 0.5,
            "Frontier Total Power": 11.5,
            "Power Usage Effectiveness?": 1.095,
        },
        {
            "Date/Time": "2023-01-01 0:20",
            "Overall-average Coolant Return Temp": "x",
            "Overall_WasteHeat": 1.1,
            "Frontier Compute Power": 10.2,
            "Frontier Facility accessory Power": 0.5,
            "Frontier Total Power": 11.2,
            "Power Usage Effectiveness?": 1.098,
        },
    ]
    # Include unused dirty column to prove it is ignored when not in usecols.
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return path


def test_frontier_loader_maps_columns_and_time_axis(tmp_path: Path) -> None:
    csv_path = _write_frontier_fixture(tmp_path / "frontier_small.csv")
    frame = load_measured_profile(csv_path, format="frontier_v1")
    assert list(frame["time_seconds"]) == pytest.approx([0.0, 600.0, 1200.0])
    assert observed_timestep_seconds(frame) == pytest.approx(600.0)
    assert frame["total_power_mw"].tolist() == pytest.approx([11.0, 11.5, 11.2])
    assert "it_power_mw" in frame.columns
    assert "cooling_power_mw" in frame.columns
    assert "auxiliary_power_mw" in frame.columns
    assert "pue_observed" in frame.columns
    assert "Overall-average Coolant Return Temp" not in frame.columns


def test_dirty_coolant_column_does_not_break_full_frontier_header(tmp_path: Path) -> None:
    # Full-ish header including the dirty string column; loader only reads mapped cols.
    path = tmp_path / "frontier_dirty.csv"
    path.write_text(
        "Date/Time,Overall-average Coolant Return Temp,Overall_WasteHeat,"
        "Frontier Compute Power,Frontier Facility accessory Power,"
        "Frontier Total Power,Power Usage Effectiveness?\n"
        "2023-01-01 0:00,not-a-float,1.0,10.0,0.5,11.0,1.05\n"
        "2023-01-01 0:10,still-bad,1.1,10.1,0.5,11.1,1.05\n",
        encoding="utf-8",
    )
    frame = load_measured_profile(path, format="frontier_v1")
    assert len(frame) == 2
    assert frame["total_power_mw"].notna().all()


def test_canonical_loader(tmp_path: Path) -> None:
    path = tmp_path / "profile.csv"
    pd.DataFrame(
        {
            "time_seconds": [0, 60, 120],
            "total_power_mw": [1.0, 1.2, 1.1],
            "it_power_mw": [0.8, 0.9, 0.85],
        }
    ).to_csv(path, index=False)
    frame = load_measured_profile(path, format="canonical_v1")
    assert len(frame) == 3
    assert frame["time_seconds"].iloc[0] == 0.0


def test_manifest_and_real_frontier_smoke() -> None:
    root = repo_root()
    csv_path = root / "datasets" / "Frontier_Dataset.csv"
    manifest_path = root / "datasets" / "frontier" / "manifest.yaml"
    if not csv_path.is_file() or not manifest_path.is_file():
        pytest.skip("Frontier dataset or manifest missing")
    manifest = load_manifest(manifest_path)
    assert manifest.dataset_id == "frontier_2023"
    assert sha256_file(csv_path) == manifest.source_sha256
    frame = load_measured_profile(csv_path, manifest=manifest, verify_hash=True)
    assert len(frame) > 40_000
    assert observed_timestep_seconds(frame) == pytest.approx(600.0)
    assert frame["time_seconds"].is_monotonic_increasing
