"""Shared helpers for ElectricalValidator tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engine.executor.models import ExecutionResult
from agents.programmer.fingerprint import spec_hash
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now

WATTS_PER_MW = 1_000_000.0


def expected_n(spec: DataCenterSpec) -> int:
    return int(round(float(spec.duration_hours) * 3600.0 / float(spec.timestep_seconds)))


def build_consistent_profile(
    spec: DataCenterSpec,
    *,
    utilization: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build a programmer-contract profile that satisfies all electrical equations."""
    n = expected_n(spec)
    dt = float(spec.timestep_seconds)
    time_seconds = np.arange(n, dtype=np.float64) * dt
    if utilization is None:
        # Smooth, correlated duty cycle so short fixtures pass plausibility
        # (random i.i.d. util fails lag-1 / looks like white noise).
        phase = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        utilization = 0.45 + 0.25 * np.sin(phase)
    utilization = np.clip(np.asarray(utilization, dtype=np.float64), 0.0, 1.0)
    if utilization.size != n:
        raise ValueError(f"utilization length {utilization.size} != expected samples {n}")

    idle = float(spec.gpu_idle_w)
    pmax = float(spec.gpu_max_w)
    gpu_power_w = idle + utilization * (pmax - idle)
    cpu = float(spec.cpu_power_w or 0.0)
    mem = float(spec.memory_power_w or 0.0)
    other = float(spec.other_node_power_w or 0.0)
    node_power_w = (
        int(spec.gpus_per_node) * gpu_power_w + cpu + mem + other
    ) / float(spec.psu_efficiency)
    it_power_mw = int(spec.number_of_nodes) * node_power_w / WATTS_PER_MW
    cooling_fraction = float(
        spec.cooling_fraction_of_overhead
        if spec.cooling_fraction_of_overhead is not None
        else 0.85
    )
    total_power_mw = it_power_mw * float(spec.pue)
    overhead = total_power_mw - it_power_mw
    cooling_power_mw = overhead * cooling_fraction
    auxiliary_power_mw = overhead * (1.0 - cooling_fraction)
    apparent_power_mva = total_power_mw / float(spec.power_factor)
    reactive_power_mvar = np.sqrt(
        np.maximum(np.square(apparent_power_mva) - np.square(total_power_mw), 0.0)
    )
    return pd.DataFrame(
        {
            "time_seconds": time_seconds,
            "total_power_mw": total_power_mw,
            "it_power_mw": it_power_mw,
            "cooling_power_mw": cooling_power_mw,
            "auxiliary_power_mw": auxiliary_power_mw,
            "gpu_utilization": utilization,
            "gpu_power_w": gpu_power_w,
            "node_power_w": node_power_w,
            "apparent_power_mva": apparent_power_mva,
            "reactive_power_mvar": reactive_power_mvar,
        }
    )


def make_execution_result(
    tmp_path: Path,
    spec: DataCenterSpec,
    frame: pd.DataFrame | None,
    *,
    run_id: str = "run-val",
    execution_id: str = "execution_001",
    status: str = "success",
    spec_hash_override: str | None = None,
) -> ExecutionResult:
    workspace = tmp_path / run_id / "executions" / execution_id / "workspace"
    outputs = workspace / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (workspace / "baseline.py").write_text("# test baseline\n", encoding="utf-8")
    load_path: str | None = None
    if frame is not None:
        csv_path = outputs / "load_profile.csv"
        frame.to_csv(csv_path, index=False)
        load_path = str(csv_path)
    return ExecutionResult(
        run_id=run_id,
        execution_id=execution_id,
        status=status,  # type: ignore[arg-type]
        baseline_generation_id="generation_001",
        design_id="design_001",
        spec_hash=spec_hash_override or spec_hash(spec),
        load_profile_path=load_path,
        timeout_seconds=60.0,
        created_at=utc_now(),
    )
