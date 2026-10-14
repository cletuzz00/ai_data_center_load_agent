"""Programmer prompt reproducibility and spec preservation."""

from __future__ import annotations

from agents.programmer.contracts import API_DESCRIPTION, PROMPT_VERSION
from agents.programmer.fingerprint import spec_hash
from agents.programmer.prompt_builder import build_programmer_prompt
from agents.requirements.schema import DataCenterSpec


def _spec(**overrides: object) -> DataCenterSpec:
    payload = {
        "site_capacity_mw": 100,
        "number_of_servers": 10_000,
        "gpus_per_server": 8,
        "gpu_idle_w": 100,
        "gpu_max_w": 700,
        "psu_efficiency": 0.95,
        "pue": 1.2,
        "power_factor": 0.95,
        "cooling_fraction_of_overhead": 0.85,
        "workload_type": "training",
        "duration_hours": 24,
        "timestep_seconds": 60,
        "random_seed": 42,
    }
    payload.update(overrides)
    return DataCenterSpec.model_validate(payload)


def test_c_prompt_preserves_canonical_values() -> None:
    prompt = build_programmer_prompt(_spec())
    assert '"site_capacity_mw": 100' in prompt or '"site_capacity_mw": 100.0' in prompt
    assert '"pue": 1.2' in prompt
    assert '"number_of_servers": 10000' in prompt
    assert "101" not in prompt.split("VALIDATED DATACENTERSPEC")[1].split("OUTPUT")[0]


def test_f_same_inputs_same_prompt() -> None:
    spec = _spec()
    first = build_programmer_prompt(
        spec,
        api_description=API_DESCRIPTION,
        prompt_version=PROMPT_VERSION,
    )
    second = build_programmer_prompt(
        spec,
        api_description=API_DESCRIPTION,
        prompt_version=PROMPT_VERSION,
    )
    assert first == second


def test_g_spec_fingerprint() -> None:
    first = spec_hash(_spec())
    same = spec_hash(_spec())
    changed = spec_hash(_spec(pue=1.3))
    assert first == same
    assert first != changed


def test_cli_contract_requires_argparse_spec() -> None:
    prompt = build_programmer_prompt(_spec())
    assert 'parser.add_argument("--spec", required=True)' in prompt
    assert "Do NOT use sys.argv[1]" in prompt
    assert PROMPT_VERSION in prompt


def test_measured_prior_section_optional() -> None:
    without = build_programmer_prompt(_spec())
    assert "MEASURED WORKLOAD PRIOR" not in without
    with_prior = build_programmer_prompt(
        _spec(),
        measured_prior=(
            "MEASURED WORKLOAD PRIOR (statistics only).\n"
            "Do not embed, copy, interpolate, or hard-code the measured time series.\n"
            "- total_power_mw peak (max): 28.5\n"
            "- total_power_mw mean: 12.2\n"
        ),
    )
    assert "### MEASURED WORKLOAD PRIOR (statistics only)" in with_prior
    assert "Do not embed, copy, interpolate" in with_prior
    assert "28.5" in with_prior
