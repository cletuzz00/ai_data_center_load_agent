"""Deterministic Analyzer plausibility repair hints."""

from __future__ import annotations

import json

from agents.analyzer.candidate_state import compute_candidate_state
from agents.analyzer.context_builder import (
    build_analyzer_context,
    build_plausibility_repair_hints,
)
from agents.analyzer.prompt_builder import build_analyzer_prompt
from engine.validation.models import ValidationViolation
from engine.validation.plausibility_config import PlausibilityConfig, LoadFactorBand
from tests.analyzer_agent.helpers import (
    BASELINE_SOURCE,
    make_designer,
    make_electrical,
    make_execution,
    make_judge,
    make_programmer,
    make_spec,
)


def _violation(
    code: str,
    message: str,
    *,
    category: str = "gpu",
    observed: float | None = None,
) -> ValidationViolation:
    return ValidationViolation(
        code=code,
        category=category,  # type: ignore[arg-type]
        severity="error",
        message=message,
        blocking=True,
        observed_value=observed,
        expected_value=None,
    )


def test_build_plausibility_repair_hints_covers_thrash_codes() -> None:
    spec = make_spec(workload_type="training")
    cfg = PlausibilityConfig(
        min_utilization_std=0.02,
        min_lag1_autocorr=0.05,
        workload_mean_util_tolerance=0.15,
        load_factor={"training": LoadFactorBand(min=0.55, max=0.98)},
    )
    electrical = make_electrical(
        spec,
        passed=False,
        score=90.0,
        violations=[
            _violation(
                "PROFILE_WHITE_NOISE",
                "lag1 autocorr=0.01 < 0.05",
                category="data_quality",
                observed=0.01,
            ),
            _violation(
                "UTILIZATION_TOO_FLAT",
                "gpu_utilization std=0.008 < 0.02",
                category="gpu",
                observed=0.008,
            ),
            _violation(
                "LOAD_FACTOR_OUT_OF_RANGE",
                "load_factor 0.984 outside [0.55, 0.98]",
                category="facility",
                observed=0.984,
            ),
            _violation(
                "WORKLOAD_MEAN_UTIL_MISMATCH",
                "mean util mismatch",
                category="gpu",
                observed=0.4,
            ),
        ],
    )
    hints = build_plausibility_repair_hints(electrical, spec, config=cfg)
    by_code = {h["code"]: h for h in hints}
    assert set(by_code) == {
        "PROFILE_WHITE_NOISE",
        "UTILIZATION_TOO_FLAT",
        "LOAD_FACTOR_OUT_OF_RANGE",
        "WORKLOAD_MEAN_UTIL_MISMATCH",
    }
    assert by_code["PROFILE_WHITE_NOISE"]["thresholds"]["min_lag1_autocorr"] == 0.05
    assert by_code["UTILIZATION_TOO_FLAT"]["thresholds"]["min_utilization_std"] == 0.02
    assert by_code["LOAD_FACTOR_OUT_OF_RANGE"]["thresholds"]["load_factor_max"] == 0.98
    assert "0.55" in str(by_code["LOAD_FACTOR_OUT_OF_RANGE"]["repair_target"])
    assert by_code["WORKLOAD_MEAN_UTIL_MISMATCH"]["thresholds"][
        "workload_mean_util_tolerance"
    ] == 0.15


def test_analyzer_context_embeds_plausibility_hints(tmp_path) -> None:
    spec = make_spec(workload_type="training")
    prog = make_programmer(spec, run_id="run-hints")
    des = make_designer(spec, run_id="run-hints")
    exe = make_execution(spec, run_id="run-hints", status="success")
    electrical = make_electrical(
        spec,
        run_id="run-hints",
        passed=False,
        score=90.0,
        violations=[
            _violation(
                "UTILIZATION_TOO_FLAT",
                "gpu_utilization std=0.008744 < 0.02",
                category="gpu",
                observed=0.008744,
            ),
            _violation(
                "LOAD_FACTOR_OUT_OF_RANGE",
                "load_factor 0.984 outside [0.55, 0.98] for workload_type=training",
                category="facility",
                observed=0.984,
            ),
        ],
    )
    judge = make_judge(spec, exe, electrical, verdict="invalid_due_to_hard_failure")
    state = compute_candidate_state(exe, electrical, judge)
    ctx = build_analyzer_context(
        spec=spec,
        candidate_source=BASELINE_SOURCE,
        programmer_result=prog,
        designer_result=des,
        execution_result=exe,
        electrical=electrical,
        judge=judge,
        candidate_state=state,
    )
    payload = json.loads(ctx.electrical_summary)
    codes = {h["code"] for h in payload["plausibility_repair_hints"]}
    assert codes == {"UTILIZATION_TOO_FLAT", "LOAD_FACTOR_OUT_OF_RANGE"}
    assert ctx.metadata["plausibility_repair_hint_codes"] == [
        "UTILIZATION_TOO_FLAT",
        "LOAD_FACTOR_OUT_OF_RANGE",
    ]
    prompt = build_analyzer_prompt(ctx)
    assert "plausibility_repair_hints" in prompt
    assert "PLAUSIBILITY REPAIR HINTS" in prompt
