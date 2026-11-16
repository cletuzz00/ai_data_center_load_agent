"""Layer-1 software test contract. Not ElectricalValidator."""

from __future__ import annotations

from agents.programmer.contracts import (
    EQUATIONS_CONTRACT,
    REQUIRED_COLUMNS,
    REQUIRED_ENTRYPOINT,
)

PROMPT_VERSION = "designer_v4"

REQUIRED_CATEGORIES = (
    "syntax",
    "unit",
    "interface",
    "output_contract",
    "bounds",
    "equation",
    "determinism",
)

REQUIRED_TEST_FILES = (
    "tests/conftest.py",
    "tests/test_syntax.py",
    "tests/test_unit.py",
    "tests/test_interface.py",
    "tests/test_equations.py",
    "tests/test_output_contract.py",
    "tests/test_determinism.py",
)

TEST_CATEGORIES_CONTRACT = f"""
LAYER 1 — Designer Agent software tests (this agent).
LAYER 2 — ElectricalValidator is a future independent checker. Do not replace it.

Required categories: {", ".join(REQUIRED_CATEGORIES)}

Syntax: baseline.py parses (ast.parse) and imports without SyntaxError
Unit: call {REQUIRED_ENTRYPOINT}(spec) and assert return type / non-empty frame
Interface: expose {REQUIRED_ENTRYPOINT}(spec) -> pandas.DataFrame
Columns: {", ".join(REQUIRED_COLUMNS)}
Timesteps: duration_hours * 3600 / timestep_seconds
Time axis: starts at origin, monotonic, constant step, no duplicates
Utilization: 0 <= gpu_utilization <= 1
GPU power: gpu_idle_w <= gpu_power_w <= gpu_max_w
Node: internal = n_gpus * gpu + cpu + memory + other; input = internal / psu_efficiency
IT: it_power_mw = n_nodes * node_input_w / 1e6
Facility: total_power_mw ≈ it_power_mw * pue
Cooling/auxiliary: overhead split via cooling_fraction_of_overhead
Apparent: apparent_power_mva ≈ total_power_mw / power_factor
Reactive: Q ≈ sqrt(S^2 - P^2)
Determinism: same spec+seed => identical profile
Seed variation: different seeds differ but stay valid
Workload types: training, inference, mixed, synthetic each produce a valid profile
Workload model (when spec.workload_model is set): profile util/load-factor stays
consistent with job classes, idle floor, and daily cycle — do not invent a model

Use the actual DataCenterSpec values. Do not hard-code a different PUE.
Use pytest and numpy.testing.allclose for floating-point checks.

CRITICAL — spec typing:
- tests/conftest.py MUST define @pytest.fixture data_center_spec -> DataCenterSpec
- Build it with DataCenterSpec.model_validate_json(spec.json text), never json.loads alone
- Call {REQUIRED_ENTRYPOINT}(data_center_spec), NEVER a dict
- Do not use spec.copy(); use data_center_spec.model_copy(update={{...}}) when mutating
- baseline.py uses attribute access (spec.gpu_idle_w); dict fixtures will fail hard

CRITICAL — workspace paths (CodeExecutor):
- Locate files with Path(__file__).resolve().parents[1] / "baseline.py" (and spec.json)
- NEVER open("../baseline.py") or other cwd-relative paths; pytest cwd is workspace/

You (the Designer) must not execute the baseline while designing.
The CodeExecutor will run these tests against baseline.py; tests MUST import and
call {REQUIRED_ENTRYPOINT} where the category requires it (unit, interface,
output_contract, bounds, equation, determinism).
Do not invent requirements. Do not perform electrical site-capacity validation.
"""

MODEL_CONTRACT = EQUATIONS_CONTRACT.strip() + "\n\n" + TEST_CATEGORIES_CONTRACT.strip()
