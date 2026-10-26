"""PCoder prompts: no measured prior; optional force-mutation nudge."""

from __future__ import annotations

from agents.pcoder.prompt_builder import build_pcoder_prompt
from tests.pcoder_agent.helpers import make_analysis, make_spec


def test_pcoder_prompt_has_no_measured_prior() -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    prompt = build_pcoder_prompt(
        spec, "def generate_load_profile(spec):\n    return None\n", analysis
    )
    assert "MEASURED WORKLOAD PRIOR" not in prompt


def test_pcoder_force_mutation_section() -> None:
    spec = make_spec()
    analysis = make_analysis(spec)
    prompt = build_pcoder_prompt(
        spec,
        "def generate_load_profile(spec):\n    return None\n",
        analysis,
        force_mutation=True,
    )
    assert "### FORCE MUTATION" in prompt
    assert "MUST change the generative" in prompt
