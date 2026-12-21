"""Chronological split and measured CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from engine.measured.cli import main
from engine.measured.loader import load_manifest, load_measured_profile
from engine.measured.split import chronological_split
from shared.paths import repo_root


def _year_frontier_fixture(path: Path) -> Path:
    rows = []
    # Jan and Oct samples so chronological cut at 2023-10-01 works.
    for month, day, total in (
        (1, 1, 11.0),
        (1, 2, 12.0),
        (9, 30, 13.0),
        (10, 1, 14.0),
        (12, 31, 15.0),
    ):
        rows.append(
            {
                "Date/Time": f"2023-{month:02d}-{day:02d} 0:00",
                "Overall_WasteHeat": 1.0,
                "Frontier Compute Power": total - 1.0,
                "Frontier Facility accessory Power": 0.5,
                "Frontier Total Power": total,
                "Power Usage Effectiveness?": 1.05,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_chronological_split_sizes(tmp_path: Path) -> None:
    csv_path = _year_frontier_fixture(tmp_path / "year.csv")
    frame = load_measured_profile(csv_path, format="frontier_v1")
    split = chronological_split(frame, train_end_exclusive="2023-10-01T00:00:00")
    assert len(split.train) == 3
    assert len(split.holdout) == 2
    assert split.train["time_seconds"].iloc[0] == pytest.approx(0.0)
    assert split.holdout["time_seconds"].iloc[0] == pytest.approx(0.0)


def test_frontier_real_split_roughly_nine_three() -> None:
    root = repo_root()
    csv_path = root / "datasets" / "Frontier_Dataset.csv"
    manifest_path = root / "datasets" / "frontier" / "manifest.yaml"
    if not csv_path.is_file():
        pytest.skip("Frontier dataset missing")
    manifest = load_manifest(manifest_path)
    frame = load_measured_profile(csv_path, manifest=manifest)
    split = chronological_split(frame, manifest=manifest)
    total = len(split.train) + len(split.holdout)
    assert total == len(frame)
    # ~9/12 vs ~3/12 of a year
    assert 0.70 <= len(split.train) / total <= 0.80
    assert 0.20 <= len(split.holdout) / total <= 0.30


def test_cli_summarize_and_score(tmp_path: Path) -> None:
    root = repo_root()
    csv_path = _year_frontier_fixture(tmp_path / "frontier.csv")
    manifest_src = root / "datasets" / "frontier" / "manifest.yaml"
    manifest = load_manifest(manifest_src)
    # Point manifest source at fixture without rewriting sha requirement.
    local_manifest = tmp_path / "manifest.yaml"
    local_manifest.write_text(
        manifest_src.read_text(encoding="utf-8").replace(
            "datasets/Frontier_Dataset.csv", str(csv_path)
        ),
        encoding="utf-8",
    )
    # Drop hash so verify is not required.
    text = local_manifest.read_text(encoding="utf-8")
    text = text.replace(manifest.source_sha256 or "", "null")
    local_manifest.write_text(text, encoding="utf-8")

    summary_out = tmp_path / "summary.json"
    assert (
        main(
            [
                "summarize",
                "--dataset",
                str(csv_path),
                "--manifest",
                str(local_manifest),
                "--output",
                str(summary_out),
            ]
        )
        == 0
    )
    summary = json.loads(summary_out.read_text(encoding="utf-8"))
    assert summary["train_rows"] == 3
    assert summary["holdout_rows"] == 2

    profile = tmp_path / "generated.csv"
    pd.DataFrame(
        {
            "time_seconds": [0.0, 600.0, 1200.0],
            "total_power_mw": [14.0, 14.5, 15.0],
            "it_power_mw": [13.0, 13.5, 14.0],
            "cooling_power_mw": [0.8, 0.8, 0.8],
            "auxiliary_power_mw": [0.2, 0.2, 0.2],
        }
    ).to_csv(profile, index=False)
    score_out = tmp_path / "score.json"
    assert (
        main(
            [
                "score",
                "--dataset",
                str(csv_path),
                "--manifest",
                str(local_manifest),
                "--profile",
                str(profile),
                "--against",
                "holdout",
                "--output",
                str(score_out),
            ]
        )
        == 0
    )
    score = json.loads(score_out.read_text(encoding="utf-8"))
    assert "realism_distance" in score["realism_score"]
    assert score["against"] == "holdout"
