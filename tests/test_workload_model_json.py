"""WorkloadModel must be JSON/YAML serializable in requirements I/O."""

from __future__ import annotations

from pathlib import Path

from agents.requirements.prompt_builder import build_communicator_prompt, build_requirements_prompt
from agents.requirements.schema import (
    DataCenterSpec,
    JobClass,
    ReadinessResult,
    RequirementsState,
    WorkloadModel,
)
from agents.requirements.storage import append_history, read_history, utc_now


def _spec_with_workload() -> DataCenterSpec:
    return DataCenterSpec(
        site_capacity_mw=100.0,
        number_of_nodes=1000,
        gpus_per_node=8,
        gpu_idle_w=100.0,
        gpu_max_w=700.0,
        psu_efficiency=0.94,
        pue=1.3,
        power_factor=0.95,
        workload_type="training",
        duration_hours=1.0,
        timestep_seconds=60,
        workload_model=WorkloadModel(
            job_classes=[
                JobClass(
                    name="train",
                    gpu_share=0.85,
                    utilization_while_running=0.9,
                    mean_duration_seconds=14400,
                    arrival_pattern="steady",
                )
            ],
            idle_floor_utilization=0.1,
        ),
    )


def test_append_history_accepts_workload_model(tmp_path: Path) -> None:
    spec = _spec_with_workload()
    append_history(
        tmp_path,
        "run-wm",
        "REQUIREMENTS_READY",
        {"spec": spec.model_dump()},  # nested model objects on purpose
        revision_number=1,
    )
    events = read_history(tmp_path, "run-wm")
    assert len(events) == 1
    assert events[0]["payload"]["spec"]["workload_model"]["idle_floor_utilization"] == 0.1


def test_requirements_prompts_dump_workload_model() -> None:
    now = utc_now()
    spec = _spec_with_workload()
    state = RequirementsState(
        run_id="run-wm",
        latest_user_message="training",
        spec=spec,
        field_sources={"workload_model": "user"},
        created_at=now,
        updated_at=now,
    )
    readiness = ReadinessResult(
        ready=True,
        missing_fields=[],
        invalid_fields=[],
        conflicting_fields=[],
        warnings=[],
        clarification_questions=[],
    )
    prompt = build_requirements_prompt(DataCenterSpec, state, readiness, "hi")
    assert "workload_model" in prompt
    assert "train" in prompt
    comm = build_communicator_prompt(spec, state, "hi")
    assert "workload_model" in comm
