"""End-to-end load profile generation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engine.electrical.load_generator import (
    LOAD_PROFILE_COLUMNS,
    generate_load_profile,
    write_load_profile_csv,
)
from engine.electrical.schema import DatacenterConfig
from engine.electrical.workload import n_steps


def test_profile_columns_and_row_count(datacenter_config: DatacenterConfig) -> None:
    frame = generate_load_profile(datacenter_config)
    assert list(frame.columns) == list(LOAD_PROFILE_COLUMNS)
    assert len(frame) == n_steps(datacenter_config.time)
    assert frame["utilization"].dtype == np.float64
    assert np.issubdtype(frame["timestamp"].dtype, np.datetime64)


def test_same_config_is_deterministic(datacenter_config: DatacenterConfig) -> None:
    first = generate_load_profile(datacenter_config)
    second = generate_load_profile(datacenter_config)
    pd.testing.assert_frame_equal(first, second)


def test_csv_export_matches_dataframe(
    datacenter_config: DatacenterConfig,
    tmp_path: Path,
) -> None:
    frame = generate_load_profile(datacenter_config)
    csv_path = write_load_profile_csv(frame, tmp_path / "load_profile.csv")
    exported = pd.read_csv(csv_path)
    assert list(exported.columns) == list(frame.columns)
    numeric_columns = [column for column in frame.columns if column != "timestamp"]
    np.testing.assert_allclose(
        exported[numeric_columns].to_numpy(dtype=np.float64),
        frame[numeric_columns].to_numpy(dtype=np.float64),
    )


def test_profile_obeys_electrical_chain(datacenter_config: DatacenterConfig) -> None:
    frame = generate_load_profile(datacenter_config)
    expected_gpu = (
        datacenter_config.gpu.p_idle_w
        + frame["utilization"]
        * (datacenter_config.gpu.p_max_w - datacenter_config.gpu.p_idle_w)
    )
    np.testing.assert_allclose(frame["p_gpu_w"], expected_gpu)
    np.testing.assert_allclose(
        frame["p_facility_w"],
        frame["p_it_w"] * datacenter_config.facility.pue,
    )
    np.testing.assert_allclose(
        np.square(frame["p_facility_w"]) + np.square(frame["q_facility_var"]),
        np.square(frame["s_facility_va"]),
    )
