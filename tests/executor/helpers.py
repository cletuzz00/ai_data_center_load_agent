"""Builders for CodeExecutor tests. Fixture programs are read as text only."""

from __future__ import annotations

import shutil
from pathlib import Path

from agents.designer.models import DesignerResult, TestPlan
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def ready_spec(**overrides: object) -> DataCenterSpec:
    payload = {
        "site_capacity_mw": 100,
        "number_of_servers": 10_000,
        "gpus_per_server": 8,
        "gpu_idle_w": 100,
        "gpu_max_w": 700,
        "cpu_power_w": 300,
        "memory_power_w": 150,
        "other_server_power_w": 100,
        "psu_efficiency": 0.95,
        "pue": 1.2,
        "power_factor": 0.95,
        "cooling_fraction_of_overhead": 0.85,
        "workload_type": "training",
        "duration_hours": 1,
        "timestep_seconds": 60,
        "random_seed": 42,
    }
    payload.update(overrides)
    return DataCenterSpec.model_validate(payload)


def fixture_source(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def install_programmer_baseline(tmp_path: Path, run_id: str, source: str) -> Path:
    path = tmp_path / run_id / "programmer" / "generation_001" / "baseline.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return path


def install_designer_tests(tmp_path: Path, run_id: str, suite: str) -> list[str]:
    source_dir = FIXTURES / suite
    dest = tmp_path / run_id / "designer" / "design_001" / "tests"
    dest.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for src in sorted(source_dir.glob("*.py")):
        target = dest / src.name
        shutil.copy2(src, target)
        written.append(str(target))
    return written


def make_programmer(
    spec: DataCenterSpec,
    *,
    run_id: str,
    output_file: str,
    source: str,
    status: str = "generated",
) -> ProgrammerResult:
    return ProgrammerResult(
        run_id=run_id,
        generation_id="generation_001",
        status=status,  # type: ignore[arg-type]
        source_code=source,
        output_file=output_file,
        generation_metadata={"spec_hash": spec_hash(spec), "spec_revision": 1},
        entrypoint="generate_load_profile",
    )


def make_designer(
    spec: DataCenterSpec,
    *,
    run_id: str,
    generated_test_files: list[str],
    status: str = "designed",
) -> DesignerResult:
    digest = spec_hash(spec)
    return DesignerResult(
        run_id=run_id,
        design_id="design_001",
        status=status,  # type: ignore[arg-type]
        spec_hash=digest,
        baseline_generation_id="generation_001",
        test_plan=TestPlan(
            baseline_generation_id="generation_001",
            spec_hash=digest,
        ),
        generated_test_files=generated_test_files,
        prompt_version="designer_v1",
        created_at="2026-01-01T00:00:00+00:00",
    )
