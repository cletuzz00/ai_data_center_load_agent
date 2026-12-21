"""Bad profiles that must be rejected; a sensible M1-like profile must pass."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.feasibility.checker import power_envelope
from engine.validation.validator import ElectricalValidator
from tests.electrical_validator.helpers import build_consistent_profile, make_execution_result


def _large_spec(**overrides: object) -> DataCenterSpec:
    payload: dict[str, object] = {
        "site_capacity_mw": 100.0,
        "number_of_nodes": 10_000,
        "gpus_per_node": 8,
        "gpu_idle_w": 100.0,
        "gpu_max_w": 700.0,
        "cpu_power_w": 350.0,
        "memory_power_w": 100.0,
        "other_node_power_w": 50.0,
        "psu_efficiency": 0.94,
        "pue": 1.3,
        "cooling_fraction_of_overhead": 0.85,
        "power_factor": 0.95,
        "workload_type": "training",
        "duration_hours": 1.0 / 60.0,  # 1 minute
        "timestep_seconds": 1,
        "random_seed": 7,
    }
    payload.update(overrides)
    return DataCenterSpec.model_validate(payload)


def _rewrite_it(frame: pd.DataFrame, it: np.ndarray, pue: float) -> pd.DataFrame:
    out = frame.copy()
    out["it_power_mw"] = it
    out["total_power_mw"] = it * pue
    overhead = out["total_power_mw"] - out["it_power_mw"]
    out["cooling_power_mw"] = overhead * 0.85
    out["auxiliary_power_mw"] = overhead * 0.15
    return out


def test_rejects_flat_1mw_on_100mw_site(tmp_path: Path) -> None:
    spec = _large_spec()
    frame = build_consistent_profile(spec)
    n = len(frame)
    flat = _rewrite_it(frame, np.full(n, 1.0 / float(spec.pue)), float(spec.pue))
    flat["gpu_utilization"] = 0.01
    result = ElectricalValidator(runs_dir=tmp_path).validate(
        spec, make_execution_result(tmp_path, spec, flat, run_id="flat1")
    )
    assert result.passed is False
    codes = {v.code for v in result.blocking_violations}
    assert "IT_POWER_BELOW_FLEET_IDLE" in codes or "PROFILE_CONSTANT" in codes


def test_rejects_constant_in_envelope(tmp_path: Path) -> None:
    spec = _large_spec()
    min_it, max_it, _, _ = power_envelope(spec)
    mid = (min_it + max_it) / 2
    frame = build_consistent_profile(spec)
    n = len(frame)
    const = _rewrite_it(frame, np.full(n, mid), float(spec.pue))
    const["gpu_utilization"] = 0.5
    result = ElectricalValidator(runs_dir=tmp_path).validate(
        spec, make_execution_result(tmp_path, spec, const, run_id="const")
    )
    assert result.passed is False
    codes = {v.code for v in result.blocking_violations}
    assert "PROFILE_CONSTANT" in codes or "UTILIZATION_TOO_FLAT" in codes


def test_rejects_white_noise(tmp_path: Path) -> None:
    spec = _large_spec()
    min_it, max_it, _, _ = power_envelope(spec)
    frame = build_consistent_profile(spec)
    n = len(frame)
    rng = np.random.default_rng(0)
    util = rng.uniform(0.2, 0.8, size=n)
    it = min_it + (max_it - min_it) * util
    noise = _rewrite_it(frame, it, float(spec.pue))
    noise["gpu_utilization"] = util
    result = ElectricalValidator(runs_dir=tmp_path).validate(
        spec, make_execution_result(tmp_path, spec, noise, run_id="noise")
    )
    assert result.passed is False
    codes = {v.code for v in result.blocking_violations}
    assert "PROFILE_WHITE_NOISE" in codes


def test_rejects_capacity_pinned(tmp_path: Path) -> None:
    spec = _large_spec(site_capacity_mw=50.0)
    frame = build_consistent_profile(spec)
    n = len(frame)
    # Pin total at capacity (IT = capacity / pue), with flat util.
    it = np.full(n, 50.0 / float(spec.pue))
    pinned = _rewrite_it(frame, it, float(spec.pue))
    pinned["gpu_utilization"] = 0.99
    result = ElectricalValidator(runs_dir=tmp_path).validate(
        spec, make_execution_result(tmp_path, spec, pinned, run_id="pinned")
    )
    assert result.passed is False
    codes = {v.code for v in result.blocking_violations}
    assert (
        "CAPACITY_PINNED" in codes
        or "SITE_CAPACITY_EXCEEDED" in codes
        or "IT_POWER_ABOVE_FLEET_MAX" in codes
        or "PROFILE_CONSTANT" in codes
    )


def test_sensible_profile_passes(tmp_path: Path) -> None:
    spec = _large_spec()
    frame = build_consistent_profile(spec)
    # Rescale the smooth util profile into the fleet envelope.
    min_it, max_it, _, _ = power_envelope(spec)
    util = frame["gpu_utilization"].to_numpy()
    it = min_it + (max_it - min_it) * util
    good = _rewrite_it(frame, it, float(spec.pue))
    # Rebuild detailed GPU/node columns consistently with util.
    idle = float(spec.gpu_idle_w)
    pmax = float(spec.gpu_max_w)
    good["gpu_power_w"] = idle + util * (pmax - idle)
    good["node_power_w"] = (
        int(spec.gpus_per_node) * good["gpu_power_w"]
        + float(spec.cpu_power_w or 0.0)
        + float(spec.memory_power_w or 0.0)
        + float(spec.other_node_power_w or 0.0)
    ) / float(spec.psu_efficiency)
    result = ElectricalValidator(runs_dir=tmp_path).validate(
        spec, make_execution_result(tmp_path, spec, good, run_id="good")
    )
    assert result.passed is True, {
        v.code: v.message for v in result.blocking_violations
    }
