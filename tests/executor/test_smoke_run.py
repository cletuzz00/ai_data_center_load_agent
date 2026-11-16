"""Baseline smoke_run executes the program without tests."""

from __future__ import annotations

from pathlib import Path

from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from engine.executor.executor import CodeExecutor


GOOD_SOURCE = '''
from pathlib import Path
import argparse
import pandas as pd
from agents.requirements.schema import DataCenterSpec

def generate_load_profile(spec: DataCenterSpec):
    n = max(2, int(round((spec.duration_hours or 1) * 3600 / (spec.timestep_seconds or 1))))
    return pd.DataFrame({
        "time_seconds": list(range(n)),
        "total_power_mw": [10.0] * n,
        "it_power_mw": [8.0] * n,
        "cooling_power_mw": [1.7] * n,
        "auxiliary_power_mw": [0.3] * n,
        "gpu_utilization": [0.5] * n,
        "gpu_power_w": [400.0] * n,
        "node_power_w": [3200.0] * n,
    })

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--output", default="outputs/load_profile.csv")
    args = p.parse_args()
    spec = DataCenterSpec.model_validate_json(Path(args.spec).read_text())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    generate_load_profile(spec).to_csv(out, index=False)

if __name__ == "__main__":
    main()
'''

BAD_SOURCE = '''
def generate_load_profile(spec):
    raise RuntimeError("boom")

if __name__ == "__main__":
    generate_load_profile(None)
'''


def _spec() -> DataCenterSpec:
    return DataCenterSpec(
        site_capacity_mw=100.0,
        number_of_nodes=10,
        gpus_per_node=8,
        gpu_idle_w=100.0,
        gpu_max_w=700.0,
        psu_efficiency=0.94,
        pue=1.3,
        power_factor=0.95,
        workload_type="training",
        duration_hours=0.01,
        timestep_seconds=1,
    )


def test_smoke_run_success(tmp_path: Path) -> None:
    prog = ProgrammerResult(
        run_id="smoke-test",
        generation_id="generation_001",
        status="generated",
        source_code=GOOD_SOURCE,
        output_file=str(tmp_path / "baseline.py"),
        generation_metadata={"spec_revision": 0, "spec_hash": "x"},
    )
    executor = CodeExecutor(runs_dir=tmp_path, run_id="smoke-test")
    result = executor.smoke_run(_spec(), prog)
    assert result.ok is True
    assert result.status == "success"
    assert result.load_profile_path is not None


def test_smoke_run_captures_failure(tmp_path: Path) -> None:
    prog = ProgrammerResult(
        run_id="smoke-test",
        generation_id="generation_002",
        status="generated",
        source_code=BAD_SOURCE,
        output_file=str(tmp_path / "baseline.py"),
        generation_metadata={"spec_revision": 0, "spec_hash": "x"},
    )
    executor = CodeExecutor(runs_dir=tmp_path, run_id="smoke-test")
    result = executor.smoke_run(_spec(), prog)
    assert result.ok is False
    assert result.status == "program_failed"
    assert "boom" in result.program_stderr or result.reasons
