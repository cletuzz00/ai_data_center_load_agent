"""Unit normalization at the extraction → state boundary, without a model server."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from agents.requirements.llm import MockRequirementsLLM, extract_from_user_text
from agents.requirements.providers.openai_compat import OpenAICompatRequirementsLLM
from agents.requirements.requirements_agent import RequirementsAgent
from agents.requirements.schema import RequirementsExtraction
from agents.requirements.state import coerce_spec_value
from agents.requirements.storage import EVENT_EXTRACTION_RESULT, load_state, read_history
from pipeline.cli import _objective_from_args, parse_args
from shared.llm.client import OpenAICompatClient


@pytest.mark.parametrize("quantity", ["2,500,000 W", "2.5e3kW", "2.5 MW", ".0025 GW"])
def test_equivalent_power_inputs(quantity: str) -> None:
    assert coerce_spec_value("site_capacity_mw", quantity) == 2.5
    for field in ("gpu_idle_w", "gpu_max_w", "cpu_power_w", "memory_power_w", "other_node_power_w"):
        assert coerce_spec_value(field, quantity) == 2_500_000


@pytest.mark.parametrize("quantity", [
    "1E+3 W/s", "+1 kilowatt per second", "60 kW/minute",
    ".06 megawatts per min", "3.6 MW/h", "0.0036 GW per hour",
])
def test_equivalent_rates(quantity: str) -> None:
    assert coerce_spec_value("max_ramp_mw_per_min", quantity) == 0.06


@pytest.mark.parametrize(("field", "value"), [
    ("site_capacity_mw", "2500"), ("cpu_power_w", "1.5e2"),
    ("max_ramp_mw_per_min", "2 kW"), ("max_ramp_mw_per_min", "3/min"),
    ("max_ramp_mw_per_min", "3 MW/day"), ("max_ramp_mw_per_min", "3 kWh/min"),
    ("gpu_max_w", "3 kW/hr"), ("memory_power_w", "1 mW"),
    ("site_capacity_mw", "2.5 kWh"), ("site_capacity_mw", "1 GW extra"),
    ("site_capacity_mw", "3,00 MW"), ("site_capacity_mw", "1e9999 GW"),
    ("site_capacity_mw", "1e-9999 W"), ("cpu_power_w", True),
    ("cpu_power_w", float("nan")), ("gpu_idle_w", float("inf")),
])
def test_dimensionally_invalid_or_ambiguous_values_do_not_merge(field: str, value: object) -> None:
    with pytest.raises((ValueError, TypeError)):
        coerce_spec_value(field, value)


BRIEF = (
    "Each GPU draws .125 kW idle and 7e2 W at max. "
    "CPU power 0.00025 MW, memory 9e1 W, other node power 0.05 kW per node. "
    "Ramp limit 3,600 kW per hour. Build a .1 GW AI data center. "
    "Use 10,000 nodes and 8 GPUs per node. PSU efficiency 0.94. "
    "PUE 1.3. Power factor 0.95. Workload type training. Duration 1 hour. Timestep 1 second."
)
SOURCE = {
    "gpu_idle_w": ".125 kW", "gpu_max_w": "7e2 W", "cpu_power_w": "0.00025 MW",
    "memory_power_w": "9e1 W", "other_node_power_w": "0.05 kW",
    "max_ramp_mw_per_min": "3,600 kW per hour", "site_capacity_mw": ".1 GW",
}
CANONICAL = {
    "gpu_idle_w": 125, "gpu_max_w": 700, "cpu_power_w": 250,
    "memory_power_w": 90, "other_node_power_w": 50,
    "max_ramp_mw_per_min": 0.06, "site_capacity_mw": 100,
}
BASELINE = {
    "number_of_nodes": 10_000, "gpus_per_node": 8, "psu_efficiency": 0.94,
    "pue": 1.3, "power_factor": 0.95, "workload_type": "training",
    "duration_hours": 1.0, "timestep_seconds": 1,
}


def _agent(tmp_path: Path, provider: str, *payloads: dict) -> RequirementsAgent:
    if provider == "mock":
        llm = MockRequirementsLLM()
    else:
        # Actual provider JSON parsing path; only the network response is stubbed.
        client = Mock(spec=OpenAICompatClient)
        client.complete.side_effect = [json.dumps(payload) for payload in payloads]
        llm = OpenAICompatRequirementsLLM(client=client)
    return RequirementsAgent(llm=llm, runs_dir=str(tmp_path), run_id="units")


@pytest.mark.parametrize("provider", ["mock", "live-style"])
def test_mixed_unit_brief_and_progressive_correction(tmp_path: Path, provider: str) -> None:
    agent = _agent(
        tmp_path, provider,
        {"extracted_fields": SOURCE | BASELINE},
        {"clarification_questions": ["What power unit did you mean for CPU power 300?"]},
        {"extracted_fields": {"cpu_power_w": ".3 kW"}},
    )
    result = agent.process(BRIEF)
    assert result.status == "ready_for_programming"
    assert result.spec is not None
    spec = result.spec.model_dump(exclude_none=True)
    assert spec == CANONICAL | BASELINE
    assert load_state(tmp_path, "units").spec == result.spec
    extraction = next(e for e in read_history(tmp_path, "units") if e["event"] == EVENT_EXTRACTION_RESULT)
    assert extraction["payload"]["extracted_fields"] == SOURCE | BASELINE

    unclear = agent.process("Change CPU power to 300.")
    assert unclear.status == "needs_clarification"
    assert any("unit" in q.lower() and "cpu" in q.lower() for q in unclear.questions)
    assert unclear.state.spec.cpu_power_w == 250
    assert unclear.state.field_sources["cpu_power_w"] == "user_turn_1"

    corrected = agent.process("CPU power (kW): .3")
    assert corrected.spec is not None
    assert corrected.spec.model_dump(exclude_none=True) == spec | {"cpu_power_w": 300}
    assert corrected.state.field_sources["cpu_power_w"] == "user_turn_3"


def test_legacy_numeric_payload_is_already_canonical(tmp_path: Path) -> None:
    # No attempt to validate a unitless natural-language claim by magnitude:
    # these are typed API values in *explicitly named* canonical fields.
    agent = RequirementsAgent(
        llm=MockRequirementsLLM(canned=[RequirementsExtraction(extracted_fields=CANONICAL | BASELINE)]),
        runs_dir=str(tmp_path), run_id="typed",
    )
    result = agent.process("Use the supplied canonical numeric spec.")
    assert result.spec is not None
    assert result.spec.model_dump(exclude_none=True) == CANONICAL | BASELINE


@pytest.mark.parametrize("model_value", [4000, "4000 MW"])
def test_model_cannot_rescale_an_existing_site(tmp_path: Path, model_value: object) -> None:
    agent = _agent(tmp_path, "live-style",
                   {"extracted_fields": {"site_capacity_mw": model_value}},
                   {"extracted_fields": {"site_capacity_mw": 5000}},
                   {"extracted_fields": {"site_capacity_mw": 5}})
    first = agent.process("Site capacity 4000 kW.")
    assert first.state.spec.site_capacity_mw == 4
    ambiguous = agent.process("Site capacity 5000.")
    assert ambiguous.status == "needs_clarification"
    assert ambiguous.state.spec.site_capacity_mw == 4
    assert "site_capacity_mw" in ambiguous.state.invalid_fields
    assert any("power unit" in q and "capacity" in q for q in ambiguous.questions)
    assert agent.process("5 MW").state.spec.site_capacity_mw == 5


def test_invalid_optional_fraction_does_not_crash_or_replace_confirmed_value(tmp_path: Path) -> None:
    agent = _agent(tmp_path, "mock")
    assert agent.process("Cooling fraction of overhead 0.8.").state.spec.cooling_fraction_of_overhead == 0.8
    bad = agent.process("Cooling fraction of overhead 8.")
    assert bad.status == "needs_clarification"
    assert "cooling_fraction_of_overhead" in bad.state.invalid_fields
    assert bad.state.spec.cooling_fraction_of_overhead == 0.8


def test_verbatim_explicit_correction_wins_over_first_capacity_mention(tmp_path: Path) -> None:
    agent = _agent(tmp_path, "live-style", {"extracted_fields": {"site_capacity_mw": "20 MW"}})
    result = agent.process("The old site capacity was 10 MW; use 20 MW instead.")
    assert result.state.spec.site_capacity_mw == 20


def test_live_style_unitless_quantity_string_requires_clarification(tmp_path: Path) -> None:
    result = _agent(tmp_path, "live-style", {
        "extracted_fields": SOURCE | BASELINE | {"site_capacity_mw": "4000"}
    }).process(BRIEF.replace(".1 GW", "4000"))
    assert result.status == "needs_clarification"
    assert result.state.spec.site_capacity_mw is None
    assert "site_capacity_mw" in result.state.invalid_fields
    assert result.questions


def test_labeled_header_unit_and_no_capacity_inference() -> None:
    extraction = extract_from_user_text("CPU .001 MW, ramp 1 MW/sec.")
    assert extraction.extracted_fields == {"cpu_power_w": ".001 MW", "max_ramp_mw_per_min": "1 MW/sec"}
    extraction = extract_from_user_text("Capacity (kW): 4000, ramp limit (GW/h): .06")
    assert extraction.extracted_fields == {"site_capacity_mw": "4000 kW", "max_ramp_mw_per_min": ".06 GW/h"}
    extraction = extract_from_user_text("A CPU draws .00012 MW. Model a 5700 kW NERSC Cori-class HPC facility.")
    assert extraction.extracted_fields == {"cpu_power_w": ".00012 MW", "site_capacity_mw": "5700 kW"}


def test_unitless_site_or_incomplete_ramp_gets_specific_questions() -> None:
    extraction = extract_from_user_text("Capacity of 4000, ramp limit is 12 MW.")
    assert not extraction.extracted_fields
    assert any("4000" in q and "unit" in q for q in extraction.clarification_questions)
    assert any("12 MW" in q and "per second" in q for q in extraction.clarification_questions)


def test_cli_target_mw_remains_numeric_mw(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["pipeline", "--target-mw", "2.5e1"])
    objective = _objective_from_args(parse_args())
    assert objective is not None
    assert objective.target_total_power_mw == 25
