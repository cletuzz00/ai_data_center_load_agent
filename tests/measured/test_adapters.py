"""Adapters for M100 / MIT / Google / Summit measured formats."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from engine.measured.loader import load_measured_profile
from shared.paths import repo_root

ROOT = repo_root()


def test_mit_adapter_units_and_time() -> None:
    frame = load_measured_profile(ROOT / "datasets/mit/1_week_data.csv", format="mit_v1")
    assert "time_seconds" in frame.columns
    assert "total_power_mw" in frame.columns
    assert frame["time_seconds"].is_monotonic_increasing
    assert float(frame["total_power_mw"].max()) < 1.0  # campus-scale MW
    assert float(frame["total_power_mw"].mean()) > 0.05


def test_m100_adapter_splits_it_and_cooling() -> None:
    frame = load_measured_profile(
        ROOT / "datasets/m100/validation_table_15.csv", format="m100_v1"
    )
    assert {"it_power_mw", "cooling_power_mw", "total_power_mw"}.issubset(frame.columns)
    assert frame["time_seconds"].is_monotonic_increasing
    # total ~= it + cooling
    delta = (frame["total_power_mw"] - frame["it_power_mw"] - frame["cooling_power_mw"]).abs()
    assert float(delta.max()) < 1e-9
    assert float(frame["total_power_mw"].mean()) > 0.5


def test_google_util_shape_proxy() -> None:
    frame = load_measured_profile(
        ROOT / "datasets/google/cella_pdu10.csv", format="google_util_v1"
    )
    assert frame["time_seconds"].is_monotonic_increasing
    assert float(frame["total_power_mw"].min()) >= 0.0
    assert float(frame["total_power_mw"].max()) <= 1.0


def test_last_power_kw_to_mw_and_zero_prefix(tmp_path: Path) -> None:
    # Leading zeros (Hawk-style) + kW → MW + unix epoch → timestamp.
    rows = [
        {"timestamp_secs": 1_700_000_000, "measured_kW": 0.0},
        {"timestamp_secs": 1_700_000_060, "measured_kW": 0.0},
        {"timestamp_secs": 1_700_000_120, "measured_kW": 3450.0},
        {"timestamp_secs": 1_700_000_180, "measured_kW": 3600.0},
    ]
    path = tmp_path / "last_tiny.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    frame = load_measured_profile(path, format="last_power_v1")
    assert len(frame) == 2
    assert "timestamp" in frame.columns
    assert float(frame["total_power_mw"].iloc[0]) == 3.45
    assert float(frame["total_power_mw"].iloc[1]) == 3.6
    assert float(frame["time_seconds"].iloc[0]) == 0.0
    assert float(frame["time_seconds"].iloc[1]) == 60.0
    # Inference path
    inferred = load_measured_profile(path)
    assert len(inferred) == 2


def test_summit_host_sum(tmp_path: Path) -> None:
    # Tiny fixture instead of the 112MB day file.
    rows = []
    for host in ("n1", "n2"):
        for i in range(3):
            rows.append(
                {
                    "timestamp": f"2020-01-01 00:00:{i*10:02d}+00:00",
                    "hostname": host,
                    "node_input_power_w": 1000.0 * (i + 1),
                }
            )
    path = tmp_path / "summit_tiny.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    frame = load_measured_profile(path, format="summit_nodes_v1")
    assert len(frame) == 3
    # Two hosts * 1000*(i+1)
    assert float(frame["total_power_mw"].iloc[0]) == 0.002
    assert float(frame["total_power_mw"].iloc[2]) == 0.006
