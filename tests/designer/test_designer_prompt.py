"""Designer prompt reproducibility."""

from __future__ import annotations

from agents.designer.contracts import PROMPT_VERSION
from agents.designer.prompt_builder import build_designer_prompt
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec


def _spec() -> DataCenterSpec:
    return DataCenterSpec(
        site_capacity_mw=100,
        number_of_servers=10_000,
        gpus_per_server=8,
        gpu_idle_w=100,
        gpu_max_w=700,
        psu_efficiency=0.95,
        pue=1.2,
        power_factor=0.95,
        workload_type="training",
        duration_hours=24,
        timestep_seconds=60,
        random_seed=42,
    )


def _programmer(spec: DataCenterSpec) -> ProgrammerResult:
    return ProgrammerResult(
        run_id="p",
        generation_id="generation_001",
        status="generated",
        source_code="def generate_load_profile(spec):\n    return None\n",
        output_file="baseline.py",
        generation_metadata={"spec_hash": spec_hash(spec)},
        entrypoint="generate_load_profile",
    )


def test_f_same_inputs_same_prompt() -> None:
    spec = _spec()
    programmer = _programmer(spec)
    source = programmer.source_code
    first = build_designer_prompt(spec, programmer, source, prompt_version=PROMPT_VERSION)
    second = build_designer_prompt(spec, programmer, source, prompt_version=PROMPT_VERSION)
    assert first == second
    assert '"pue": 1.2' in first
    assert PROMPT_VERSION in first
    assert "tests/test_syntax.py" in first
    assert "tests/test_unit.py" in first
    assert "syntax" in first
    assert "unit" in first
    assert "DataCenterSpec.model_validate_json" in first
    assert "never pass a dict" in first.lower() or "NEVER" in first
    assert "data_center_spec.model_copy" in first
