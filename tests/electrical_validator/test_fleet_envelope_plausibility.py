"""Fleet envelope and plausibility checks reject nonsense profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd

from agents.requirements.schema import DataCenterSpec, WorkloadModel, JobClass
from engine.feasibility.checker import power_envelope
from engine.validation.checks.fleet_envelope import validate_fleet_envelope
from engine.validation.checks.plausibility import validate_plausibility
from engine.validation.config import ValidationToleranceConfig
from engine.validation.plausibility_config import PlausibilityConfig, LoadFactorBand
from engine.validation.scoring import compute_score
from engine.validation.models import CheckResult


def _spec(**overrides: object) -> DataCenterSpec:
    payload = {
        "site_capacity_mw": 100.0,
        "number_of_nodes": 10000,
        "gpus_per_node": 8,
        "gpu_idle_w": 100.0,
        "gpu_max_w": 700.0,
        "psu_efficiency": 0.94,
        "pue": 1.3,
        "power_factor": 0.95,
        "workload_type": "training",
        "duration_hours": 1.0,
        "timestep_seconds": 1,
    }
    payload.update(overrides)
    return DataCenterSpec.model_validate(payload)


def _frame(n: int, it_mw: np.ndarray, util: np.ndarray | None = None) -> pd.DataFrame:
    pue = 1.3
    total = it_mw * pue
    cooling = (total - it_mw) * 0.85
    aux = total - it_mw - cooling
    util = util if util is not None else np.full(n, 0.7)
    return pd.DataFrame(
        {
            "time_seconds": np.arange(n, dtype=float),
            "total_power_mw": total,
            "it_power_mw": it_mw,
            "cooling_power_mw": cooling,
            "auxiliary_power_mw": aux,
            "gpu_utilization": util,
            "gpu_power_w": 100.0 + util * 600.0,
            "node_power_w": (100.0 + util * 600.0) * 8 / 0.94,
        }
    )


def test_fleet_envelope_rejects_far_below_idle() -> None:
    spec = _spec()
    min_it, max_it, _, _ = power_envelope(spec)
    n = 60
    frame = _frame(n, np.full(n, min_it * 0.01))
    result = validate_fleet_envelope(frame, spec, ValidationToleranceConfig())
    assert result.passed is False
    assert any(v.code == "IT_POWER_BELOW_FLEET_IDLE" for v in result.violations)


def test_fleet_envelope_accepts_in_range() -> None:
    spec = _spec()
    min_it, max_it, _, _ = power_envelope(spec)
    n = 60
    mid = (min_it + max_it) / 2
    util = 0.3 + 0.4 * np.sin(np.linspace(0, 6, n))
    util = np.clip(util, 0.05, 0.95)
    # Scale IT roughly with util inside the envelope.
    it = min_it + (max_it - min_it) * util
    frame = _frame(n, it, util)
    result = validate_fleet_envelope(frame, spec, ValidationToleranceConfig())
    assert result.passed is True


def test_plausibility_rejects_constant() -> None:
    spec = _spec()
    min_it, max_it, _, _ = power_envelope(spec)
    n = 120
    mid = (min_it + max_it) / 2
    frame = _frame(n, np.full(n, mid), np.full(n, 0.5))
    cfg = PlausibilityConfig(
        min_total_cv=0.01,
        min_utilization_std=0.05,
        load_factor={"training": LoadFactorBand(min=0.2, max=0.99)},
    )
    result = validate_plausibility(
        frame, spec, ValidationToleranceConfig(), plausibility=cfg
    )
    codes = {v.code for v in result.violations}
    assert "PROFILE_CONSTANT" in codes or "UTILIZATION_TOO_FLAT" in codes


def test_skipped_equation_checks_earn_no_score() -> None:
    results = [
        CheckResult(check_name="data_quality", passed=True),
        CheckResult(check_name="gpu", passed=True, skipped=True),
        CheckResult(check_name="node", passed=True, skipped=True),
        CheckResult(check_name="it_power", passed=True, skipped=True),
        CheckResult(check_name="fleet_envelope", passed=True),
        CheckResult(check_name="facility", passed=True),
        CheckResult(check_name="capacity", passed=True),
        CheckResult(check_name="plausibility", passed=True),
        CheckResult(check_name="time_axis", passed=True),
        CheckResult(check_name="ramp_rate", passed=True, skipped=True),
        CheckResult(check_name="power_factor", passed=True, skipped=True),
        CheckResult(check_name="reactive_power", passed=True, skipped=True),
    ]
    score = compute_score(results)
    # gpu/node/it skipped -> those points missing
    assert score < 100.0
    assert score > 0.0


def test_workload_model_expected_util() -> None:
    from engine.workload.expected import expected_mean_utilization

    model = WorkloadModel(
        job_classes=[
            JobClass(
                name="train",
                gpu_share=0.8,
                utilization_while_running=0.9,
                mean_duration_seconds=3600,
                arrival_pattern="steady",
            )
        ],
        idle_floor_utilization=0.1,
    )
    mean = expected_mean_utilization(model)
    assert 0.7 < mean <= 1.0
