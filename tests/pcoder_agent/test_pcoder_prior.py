"""PCoder prompt includes optional measured prior."""

from __future__ import annotations

from agents.pcoder.prompt_builder import build_pcoder_prompt
from tests.pcoder_agent.helpers import make_analysis, make_spec


def test_pcoder_prompt_measured_prior_optional() -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    without = build_pcoder_prompt(spec, "def generate_load_profile(spec):\n    return None\n", analysis)
    assert "MEASURED WORKLOAD PRIOR" not in without
    with_prior = build_pcoder_prompt(
        spec,
        "def generate_load_profile(spec):\n    return None\n",
        analysis,
        measured_prior=(
            "MEASURED WORKLOAD PRIOR (statistics only).\n"
            "Do not embed, copy, interpolate, or hard-code the measured time series.\n"
            "- total_power_mw peak (max): 28.5\n"
        ),
    )
    assert "### MEASURED WORKLOAD PRIOR (statistics only)" in with_prior
    assert "Do not embed, copy, interpolate" in with_prior
