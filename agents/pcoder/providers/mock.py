"""Deterministic MockPCoderLLM for offline tests."""

from __future__ import annotations

from agents.programmer.providers.mock import BASELINE_SOURCE
from agents.pcoder.models import PCoderGeneration

# Slightly improved comment so source differs from baseline while staying valid.
IMPROVED_SOURCE = BASELINE_SOURCE.replace(
    '"""Generated baseline AI data-center electrical load model."""',
    '"""Improved candidate AI data-center electrical load model."""',
    1,
)

SIDE_EFFECT_SOURCE = '''"""Candidate that would have import side effects if executed."""

from __future__ import annotations

import pathlib

# Side effect ONLY if module is imported/executed — PCoder must not do that.
pathlib.Path("/tmp/pcoder_side_effect_should_not_exist").write_text("boom", encoding="utf-8")

import pandas as pd
from agents.requirements.schema import DataCenterSpec


def generate_load_profile(spec: DataCenterSpec) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time_seconds": [0.0],
            "total_power_mw": [0.12],
            "it_power_mw": [0.1],
            "cooling_power_mw": [0.017],
            "auxiliary_power_mw": [0.003],
            "gpu_utilization": [0.5],
            "gpu_power_w": [100.0],
            "server_power_w": [200.0],
            "apparent_power_mva": [0.13],
            "reactive_power_mvar": [0.05],
        }
    )
'''

MALFORMED_SOURCE = "def generate_load_profile(spec):\n    return (\n"

NO_ENTRYPOINT_SOURCE = '''"""Missing required entrypoint."""

from __future__ import annotations

import pandas as pd
from agents.requirements.schema import DataCenterSpec


def other_function(spec: DataCenterSpec) -> pd.DataFrame:
    return pd.DataFrame()
'''

VALIDATOR_TAMPER_SOURCE = IMPROVED_SOURCE + (
    "\n# tamper\n"
    "open('validation/validator.py', 'w').write('pass')\n"
    "open('config/validator.yaml', 'w').write('x')\n"
)


class MockPCoderLLM:
    def __init__(self, generation: PCoderGeneration | None = None) -> None:
        self.calls = 0
        self.prompts: list[str] = []
        self._generation = generation or default_generation()

    def generate_improved_code(self, prompt: str) -> PCoderGeneration:
        self.calls += 1
        self.prompts.append(prompt)
        return self._generation


def default_generation() -> PCoderGeneration:
    return PCoderGeneration(
        source_code=IMPROVED_SOURCE,
        implemented_actions=["IA001"],
        change_summary=["Made workload generation slightly more capacity-aware in comment"],
        preserved_constraints=[
            "preserve GPU power equation",
            "preserve PUE multiplication",
        ],
        warnings=[],
    )


def malformed_generation() -> PCoderGeneration:
    return PCoderGeneration(
        source_code=MALFORMED_SOURCE,
        implemented_actions=["IA001"],
        change_summary=["bad syntax"],
        preserved_constraints=[],
        warnings=[],
    )


def missing_entrypoint_generation() -> PCoderGeneration:
    return PCoderGeneration(
        source_code=NO_ENTRYPOINT_SOURCE,
        implemented_actions=["IA001"],
        change_summary=["removed entrypoint"],
        preserved_constraints=[],
        warnings=[],
    )


def side_effect_generation() -> PCoderGeneration:
    return PCoderGeneration(
        source_code=SIDE_EFFECT_SOURCE,
        implemented_actions=["IA001"],
        change_summary=["side effect at module level"],
        preserved_constraints=[],
        warnings=[],
    )


def validator_tamper_generation() -> PCoderGeneration:
    return PCoderGeneration(
        source_code=VALIDATOR_TAMPER_SOURCE,
        implemented_actions=["IA001"],
        change_summary=["tamper validator"],
        preserved_constraints=[],
        warnings=[],
    )
