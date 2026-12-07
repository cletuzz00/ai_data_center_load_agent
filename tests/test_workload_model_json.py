"""WorkloadModel must be JSON/YAML serializable in requirements I/O."""

from __future__ import annotations

from pathlib import Path

from agents.requirements.llm import MockRequirementsLLM
from agents.requirements.prompt_builder import build_communicator_prompt, build_requirements_prompt
from agents.requirements.requirements_agent import RequirementsAgent
from agents.requirements.schema import (
    DataCenterSpec,
    JobClass,
    RequirementsExtraction,
    RequirementsState,
    WorkloadModel,
)
from agents.requirements.storage import append_history, load_state, read_history, save_state, utc_now
from agents.requirements.validator import evaluate_readiness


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


def test_legacy_model_round_trips_without_entering_conversation(tmp_path: Path) -> None:
    now = utc_now()
    spec = _spec_with_workload()
    state = RequirementsState(
        run_id="run-wm",
        latest_user_message="training",
        spec=spec,
        field_sources={"workload_model": "user"},
        ambiguities=["What job arrival rate should be used?"],
        created_at=now,
        updated_at=now,
    )
    save_state(state, tmp_path)
    state = load_state(tmp_path, state.run_id)
    readiness = evaluate_readiness(state)
    assert readiness.ready
    prompt = build_requirements_prompt(DataCenterSpec, state, readiness, "hi")
    comm = build_communicator_prompt(spec, state, "hi")
    for context in (prompt, comm):
        assert "workload_type" in context
        for marker in ("workload_model", "job_classes", "idle_floor_utilization",
                       "daily_cycle", "arrival rate"):
            assert marker not in context

    unsolicited = RequirementsExtraction(extracted_fields={"workload_model": {"job_classes": []}})
    agent = RequirementsAgent(llm=MockRequirementsLLM([unsolicited]), run_id=state.run_id,
                              runs_dir=str(tmp_path))
    result = agent.process("No change to the electrical assumptions.")
    assert result.status == "ready_for_programming"
    assert result.spec == spec
    assert result.state.field_sources == state.field_sources
    assert load_state(tmp_path, state.run_id).spec == spec


def test_legacy_structured_spec_still_validated(tmp_path: Path) -> None:
    now = utc_now()
    spec = _spec_with_workload().model_copy(update={"workload_model": WorkloadModel()})
    state = RequirementsState(run_id="invalid", spec=spec, created_at=now, updated_at=now)
    readiness = evaluate_readiness(state)
    assert not readiness.ready
    assert readiness.invalid_fields == ["workload_model"]
    save_state(state, tmp_path)
    agent = RequirementsAgent(llm=MockRequirementsLLM(), runs_dir=str(tmp_path), run_id=state.run_id)
    result = agent.process("No change.")
    assert result.status == "needs_clarification"
    assert result.state.spec.workload_model == spec.workload_model
    assert "correct or remove" in result.questions[0]
