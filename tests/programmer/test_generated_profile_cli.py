"""Replay generated candidates outside the checkout with the executor's environment."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents.pcoder.providers.mock import IMPROVED_SOURCE
from agents.programmer.contracts import DETAILED_COLUMNS, PRIMARY_COLUMNS
from agents.programmer.providers.mock import BASELINE_SOURCE
from engine.executor.environment import build_safe_env


@pytest.mark.parametrize("source", [BASELINE_SOURCE, IMPROVED_SOURCE], ids=["baseline", "pcoder"])
def test_candidate_replays_from_final_package(tmp_path: Path, source: str) -> None:
    # Legacy JSON: no optional ramp, overhead split, or node accessory fields.
    spec = {
        "number_of_nodes": 5000, "gpus_per_node": 4,
        "gpu_idle_w": 100, "gpu_max_w": 500, "psu_efficiency": 0.8,
        "pue": 1.25, "power_factor": 1.0, "site_capacity_mw": 20,
        "duration_hours": 6, "timestep_seconds": 60,
        "workload_type": "mixed", "random_seed": 7,
    }
    spec_path = tmp_path / "specification.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    env = build_safe_env(tmp_path)
    for filename in ("baseline.py", "final_load_generator.py"):
        (tmp_path / filename).write_text(source, encoding="utf-8")
        csv = tmp_path / "outputs" / f"{filename}.csv"
        subprocess.run(
            [sys.executable, filename, "--spec", str(spec_path), "--output", str(csv)],
            cwd=tmp_path, env=env, check=True, capture_output=True, text=True, timeout=30,
        )
        frame = pd.read_csv(csv)
        assert tuple(frame) == PRIMARY_COLUMNS + DETAILED_COLUMNS
        assert len(frame) == 360
        assert frame.gpu_utilization.std() > 0
        assert frame.gpu_utilization.autocorr() > 0.5
        np.testing.assert_allclose(frame.gpu_power_w, 100 + 400 * frame.gpu_utilization)
        np.testing.assert_allclose(frame.node_power_w, 5 * frame.gpu_power_w)
        np.testing.assert_allclose(frame.it_power_mw, frame.node_power_w / 200)
        np.testing.assert_allclose(frame.total_power_mw, 1.25 * frame.it_power_mw)
        np.testing.assert_allclose(frame.cooling_power_mw, 0.85 * 0.25 * frame.it_power_mw)
        assert (frame.reactive_power_mvar == 0).all()

    # Packaging renames but does not modify the selected candidate.
    assert (tmp_path / "outputs/baseline.py.csv").read_bytes() == (
        tmp_path / "outputs/final_load_generator.py.csv"
    ).read_bytes()
