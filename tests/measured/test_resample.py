"""Resample / score-alignment tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.measured.cli import main
from engine.measured.features import extract_features
from engine.measured.loader import load_manifest, observed_timestep_seconds
from engine.measured.resample import (
    align_candidate_for_scoring,
    resample_to_timestep,
    resolve_score_timestep,
)
from shared.paths import repo_root


def _fine_sine_profile(*, duration_s: float = 3600.0, dt: float = 1.0) -> pd.DataFrame:
    """1 Hz profile with a slow envelope so 600 s means are predictable."""
    n = int(duration_s / dt)
    t = np.arange(n, dtype=float) * dt
    # Constant within each 600 s window: 10, 20, 30, ..., cycling by hour sixths.
    bin600 = np.floor(t / 600.0).astype(int)
    base = 10.0 + 5.0 * (bin600 % 6)
    # Alternating ±2 MW each sample: huge 1 s ramps, ~0 mean over 600 s bins.
    noise = 2.0 * np.where((np.arange(n) % 2) == 0, 1.0, -1.0)
    total = base + noise
    it = total / 1.2
    cooling = (total - it) * 0.85
    aux = (total - it) * 0.15
    return pd.DataFrame(
        {
            "time_seconds": t,
            "total_power_mw": total,
            "it_power_mw": it,
            "cooling_power_mw": cooling,
            "auxiliary_power_mw": aux,
        }
    )


def test_resample_to_timestep_means_fine_series() -> None:
    fine = _fine_sine_profile(duration_s=1800.0, dt=1.0)
    coarse = resample_to_timestep(fine, 600.0)
    assert len(coarse) == 3
    assert observed_timestep_seconds(coarse) == pytest.approx(600.0)
    # Noise averages out; each bin mean ≈ base level.
    assert coarse["total_power_mw"].iloc[0] == pytest.approx(10.0, abs=0.05)
    assert coarse["total_power_mw"].iloc[1] == pytest.approx(15.0, abs=0.05)
    assert coarse["total_power_mw"].iloc[2] == pytest.approx(20.0, abs=0.05)
    # PUE recomputed from aggregated powers.
    assert coarse["pue_observed"].iloc[0] == pytest.approx(1.2, rel=1e-6)


def test_align_downsamples_when_finer() -> None:
    fine = _fine_sine_profile(duration_s=1200.0, dt=1.0)
    aligned, meta = align_candidate_for_scoring(fine, 600.0)
    assert meta["align_action"] == "downsample_mean"
    assert meta["resampled"] is True
    assert meta["candidate_timestep_native"] == pytest.approx(1.0)
    assert meta["score_timestep_seconds"] == pytest.approx(600.0)
    assert meta["n_samples_native"] == 1200
    assert meta["n_samples_scored"] == 2
    assert observed_timestep_seconds(aligned) == pytest.approx(600.0)


def test_align_noop_when_matched() -> None:
    frame = pd.DataFrame(
        {
            "time_seconds": [0.0, 600.0, 1200.0],
            "total_power_mw": [10.0, 11.0, 12.0],
        }
    )
    aligned, meta = align_candidate_for_scoring(frame, 600.0)
    assert meta["align_action"] == "none"
    assert meta["resampled"] is False
    assert len(aligned) == 3


def test_align_skips_upsample_when_coarser() -> None:
    frame = pd.DataFrame(
        {
            "time_seconds": [0.0, 1200.0, 2400.0],
            "total_power_mw": [10.0, 11.0, 12.0],
        }
    )
    aligned, meta = align_candidate_for_scoring(frame, 600.0)
    assert meta["align_action"] == "skipped_coarser"
    assert meta["resampled"] is False
    assert len(aligned) == 3


def test_downsample_collapses_ramp_magnitude() -> None:
    fine = _fine_sine_profile(duration_s=3600.0, dt=1.0)
    fine_feats = extract_features(fine)
    coarse = resample_to_timestep(fine, 600.0)
    coarse_feats = extract_features(coarse)
    assert fine_feats.p95_abs_ramp_mw_per_min is not None
    assert coarse_feats.p95_abs_ramp_mw_per_min is not None
    # 1 Hz sine noise → huge MW/min; 600 s means → small ramps.
    assert fine_feats.p95_abs_ramp_mw_per_min > 10.0
    assert coarse_feats.p95_abs_ramp_mw_per_min < fine_feats.p95_abs_ramp_mw_per_min / 10.0


def test_resolve_score_timestep_prefers_observed() -> None:
    frame = pd.DataFrame(
        {
            "time_seconds": [0.0, 600.0, 1200.0],
            "total_power_mw": [1.0, 2.0, 3.0],
        }
    )
    assert resolve_score_timestep(frame, manifest_timestep_seconds=999.0) == pytest.approx(
        600.0
    )


def test_cli_score_aligns_1s_profile(tmp_path: Path) -> None:
    root = repo_root()
    # Frontier-like CSV with explicit 600 s spacing (train + holdout months).
    rows = []
    stamps = [
        ("2023-01-01 0:00", 11.0),
        ("2023-01-01 0:10", 11.2),
        ("2023-09-30 0:00", 12.0),
        ("2023-10-01 0:00", 14.0),
        ("2023-10-01 0:10", 14.2),
        ("2023-10-01 0:20", 14.4),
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
    csv_path = tmp_path / "frontier.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    manifest_src = root / "datasets" / "frontier" / "manifest.yaml"
    manifest = load_manifest(manifest_src)
    local_manifest = tmp_path / "manifest.yaml"
    text = manifest_src.read_text(encoding="utf-8").replace(
        "datasets/Frontier_Dataset.csv", str(csv_path)
    )
    text = text.replace(manifest.source_sha256 or "", "null")
    local_manifest.write_text(text, encoding="utf-8")

    # 1 s profile over 20 minutes → should downsample to ~2 bins at 600 s.
    profile = tmp_path / "gen_1s.csv"
    _fine_sine_profile(duration_s=1200.0, dt=1.0).to_csv(profile, index=False)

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
    payload = json.loads(score_out.read_text(encoding="utf-8"))
    assert payload["alignment"]["align_action"] == "downsample_mean"
    assert payload["alignment"]["score_timestep_seconds"] == pytest.approx(600.0)
    assert payload["candidate_features"]["timestep_seconds"] == pytest.approx(600.0)
    assert payload["candidate_features"]["n_samples"] == 2
