"""Layer-1 software test contract. Not ElectricalValidator."""

from __future__ import annotations

from agents.programmer.contracts import (
    EQUATIONS_CONTRACT,
    REQUIRED_COLUMNS,
    REQUIRED_ENTRYPOINT,
)

PROMPT_VERSION = "designer_v2"

REQUIRED_CATEGORIES = (
    "interface",
    "output_contract",
    "bounds",
    "equation",
    "determinism",
)

REQUIRED_TEST_FILES = (
    "tests/conftest.py",
    "tests/test_interface.py",
    "tests/test_equations.py",
    "tests/test_output_contract.py",
    "tests/test_determinism.py",
)

TEST_CATEGORIES_CONTRACT = f"""
LAYER 1 — Designer Agent software tests (this agent).
LAYER 2 — ElectricalValidator is a future independent checker. Do not replace it.

Required categories: {", ".join(REQUIRED_CATEGORIES)}

Interface: expose {REQUIRED_ENTRYPOINT}(spec) -> pandas.DataFrame
Columns: {", ".join(REQUIRED_COLUMNS)}
Timesteps: duration_hours * 3600 / timestep_seconds
Time axis: starts at origin, monotonic, constant step, no duplicates
Utilization: 0 <= gpu_utilization <= 1
GPU power: gpu_idle_w <= gpu_power_w <= gpu_max_w
Server: internal = n_gpus * gpu + cpu + memory + other; input = internal / psu_efficiency
IT: it_power_mw = n_servers * server_input_w / 1e6
Facility: facility_power_mw ≈ it_power_mw * pue
Apparent: apparent_power_mva ≈ facility_power_mw / power_factor
Reactive: Q ≈ sqrt(S^2 - P^2)
Determinism: same spec+seed => identical profile
Seed variation: different seeds differ but stay valid
Workload types: training, inference, mixed, synthetic each produce a valid profile

Use the actual DataCenterSpec values. Do not hard-code a different PUE.
Use pytest and numpy.testing.allclose for floating-point checks.
Do not execute the baseline. Do not claim tests passed.
Do not invent requirements. Do not perform electrical site-capacity validation.
"""

MODEL_CONTRACT = EQUATIONS_CONTRACT.strip() + "\n\n" + TEST_CATEGORIES_CONTRACT.strip()
