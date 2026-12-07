"""Exercise the actual baseline CLI and the smoke/repair result contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from engine.executor.executor import CodeExecutor
from engine.executor.models import SmokeRunResult


HEADER = (
    "time_seconds,total_power_mw,it_power_mw,cooling_power_mw,auxiliary_power_mw,"
    "gpu_utilization,gpu_power_w,node_power_w\n"
)


def _csv_program(contents: str) -> str:
    return f"""\
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--spec", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
Path(args.output).write_text({contents!r}, encoding="utf-8")
"""


def _spec() -> DataCenterSpec:
    return DataCenterSpec(
        site_capacity_mw=100.0,
        number_of_nodes=10,
        gpus_per_node=8,
        gpu_idle_w=200.0,
        gpu_max_w=600.0,
        psu_efficiency=1.0,
        pue=1.25,
        power_factor=0.95,
        workload_type="training",
        duration_hours=2 / 3600,
        timestep_seconds=1,
    )


def _smoke(
    tmp_path: Path, source: str, spec: DataCenterSpec | None = None
) -> SmokeRunResult:
    prog = ProgrammerResult(
        run_id="smoke-test",
        generation_id="generation_001",
        status="generated",
        source_code=source,
        output_file=str(tmp_path / "baseline.py"),
        generation_metadata={"spec_revision": 0, "spec_hash": "x"},
    )
    executor = CodeExecutor(runs_dir=tmp_path, run_id="smoke-test")
    result = executor.smoke_run(_spec() if spec is None else spec, prog)
    assert len(executor.commands) == 1  # Smoke never runs generated tests.
    return result


@pytest.mark.parametrize(
    ("nodes", "row"),
    [
        (1, "1.25e-6,1e-6,2e-7,5e-8,0.5,1,1"),
        (10, "0.04,0.032,0.0064,0.0016,0.5,400,3200"),
        (200, "1.25,1,0.2,0.05,0.5,625,5000"),
        (200_000, "1250.0004,1000,200.00032,50.00008,0.5,625,5000"),
        (1, "0,0,0,0,0,0,0"),
    ],
    ids=["watts", "kilowatts", "megawatts", "gigawatts-with-roundoff", "zero"],
)
def test_valid_constant_power_at_any_scale(tmp_path: Path, nodes: int, row: str) -> None:
    spec = _spec().model_copy(update={"number_of_nodes": nodes, "site_capacity_mw": 2000.0})
    result = _smoke(tmp_path, _csv_program(f"{HEADER}0,{row}\n1,{row}"), spec)
    assert result.ok, result.reasons
    assert result.status == "success"
    assert result.load_profile_path is not None


def test_smoke_run_captures_failure(tmp_path: Path) -> None:
    result = _smoke(tmp_path, 'raise RuntimeError("boom")')
    assert result.ok is False
    assert result.status == "program_failed"
    assert "boom" in result.program_stderr


@pytest.mark.parametrize(
    ("rows", "expected", "observed", "line"),
    [
        # All component sums and PUEs reconcile and total stays below 100 MW;
        # only node watts expose the /1000 and flat IT clamp errors.
        ("0,40,32,6.4,1.6,.5,400,3200\n1,60,48,9.6,2.4,1,600,4800", 0.032, 32, 2),
        ("0,.04,0.032,.0064,.0016,.5,400,3200\n1,.04,0.032,.0064,.0016,1,600,4800", 0.048, 0.032, 3),
    ],
    ids=["watts-divided-by-1000", "flat-clamp-after-first-valid-row"],
)
def test_bad_fleet_identity_reaches_repair_feedback(
    tmp_path: Path, rows: str, expected: float, observed: float, line: int
) -> None:
    result = _smoke(tmp_path, _csv_program(HEADER + rows))
    assert not result.ok and result.status == "program_failed"
    assert result.program_return_code == 0 and result.missing_columns == []
    assert result.load_profile_path is None
    (reason,) = result.reasons
    assert f"line {line}: it_power_mw expected {expected:g} MW" in reason
    assert f"observed {observed:g} MW" in reason
    assert "W/node" in reason and "W/MW" in reason
    artifact = tmp_path / "smoke-test" / "smoke" / result.smoke_id / "smoke_result.json"
    assert json.loads(artifact.read_text())["reasons"] == result.reasons


def test_bad_pue_despite_balanced_component_sum(tmp_path: Path) -> None:
    result = _smoke(tmp_path, _csv_program(HEADER + "0,0.036,0.032,0.003,0.001,.5,400,3200"))
    assert not result.ok
    (reason,) = result.reasons
    assert "total_power_mw expected 0.04 MW" in reason and "PUE 1.25" in reason
    assert "observed 0.036 MW" in reason


@pytest.mark.parametrize(
    ("total", "it", "node", "bad_column", "observed"),
    [
        ("inf", "inf", "inf", "node_power_w", "inf"),
        ("inf", "inf", "3200", "it_power_mw", "inf"),
        ("NaN", "0.032", "3200", "total_power_mw", "NaN"),
        ("", "0.032", "3200", "total_power_mw", "<empty> MW"),
        ("0.04", "invalid", "3200", "it_power_mw", "invalid"),
        # A fixed MW absolute tolerance would miss this one-watt discrepancy.
        ("0", "0", "0.1", "it_power_mw", "0 MW"),
    ],
)
def test_nonfinite_or_small_scale_mismatch(
    tmp_path: Path, total: str, it: str, node: str, bad_column: str, observed: str
) -> None:
    result = _smoke(tmp_path, _csv_program(HEADER + f"0,{total},{it},0,0,.5,400,{node}"))
    assert not result.ok
    (reason,) = result.reasons
    assert bad_column in reason and "expected" in reason and observed in reason


def test_missing_column_report_is_preserved(tmp_path: Path) -> None:
    result = _smoke(tmp_path, _csv_program(HEADER.replace("gpu_power_w,", "")))
    assert not result.ok and result.missing_columns == ["gpu_power_w"]
    assert result.reasons == ["load_profile.csv is missing required columns: gpu_power_w"]


def test_header_only_is_not_a_valid_profile(tmp_path: Path) -> None:
    result = _smoke(tmp_path, _csv_program(HEADER))
    assert not result.ok and "no data rows" in result.reasons[0]
