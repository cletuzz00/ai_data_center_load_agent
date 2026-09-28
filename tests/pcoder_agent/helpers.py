"""Helpers for PCoderAgent tests."""

from __future__ import annotations

from agents.analyzer.models import (
    AnalysisResult,
    EvidenceSummary,
    ImprovementAction,
    PreservationConstraint,
    RootCause,
)
from agents.analyzer.providers.mock import default_repair_response
from agents.programmer.fingerprint import spec_hash
from agents.programmer.providers.mock import BASELINE_SOURCE
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import utc_now
from tests.judge_agent.helpers import make_spec

__all__ = [
    "BASELINE_SOURCE",
    "make_analysis",
    "make_prohibited_analysis",
    "make_spec",
    "make_test_weakening_analysis",
]


def make_analysis(
    spec: DataCenterSpec,
    *,
    run_id: str = "run-pcoder",
    candidate_id: str = "generation_001",
    recommended_next_action: str = "repair_candidate",
    status: str = "completed",
    candidate_state: str = "electrical_failure",
) -> AnalysisResult:
    llm = default_repair_response()
    return AnalysisResult(
        run_id=run_id,
        analysis_id="analysis_001",
        status=status,  # type: ignore[arg-type]
        candidate_id=candidate_id,
        spec_hash=spec_hash(spec),
        execution_id="exec_001",
        validation_id="val_001",
        judge_id="judge_001",
        candidate_state=candidate_state,  # type: ignore[arg-type]
        root_causes=llm.root_causes,
        improvement_actions=llm.improvement_actions,
        constraints_to_preserve=llm.constraints_to_preserve,
        do_not_change=llm.do_not_change,
        evidence_summary=EvidenceSummary(
            execution_status="success",
            tests_passed=5,
            tests_failed=0,
            electrical_passed=False,
            electrical_score=0.7,
            blocking_violation_codes=["SITE_CAPACITY_EXCEEDED"],
            judge_verdict="needs_revision",
            judge_status="completed",
        ),
        recommended_next_action=recommended_next_action,  # type: ignore[arg-type]
        model_provider="mock",
        model_name="mock-analyzer",
        created_at=utc_now(),
        explanation=llm.explanation,
    )


def make_prohibited_analysis(spec: DataCenterSpec, **kwargs) -> AnalysisResult:
    base = make_analysis(spec, **kwargs)
    return base.model_copy(
        update={
            "improvement_actions": [
                ImprovementAction(
                    id="IA_BAD",
                    priority=1,
                    category="capacity",
                    target_location="ElectricalValidator",
                    description="Modify ElectricalValidator threshold to pass capacity check",
                    rationale="Weaken the tolerance so SITE_CAPACITY_EXCEEDED disappears",
                    addresses_root_causes=["RC001"],
                    required_constraints=[],
                    expected_effect="validator passes without code change",
                    risk="high",
                    verification=["validator score = 100"],
                )
            ],
            "root_causes": [
                RootCause(
                    id="RC001",
                    category="capacity",
                    severity="critical",
                    description="capacity exceedance",
                    evidence=["SITE_CAPACITY_EXCEEDED"],
                )
            ],
        }
    )


def make_test_weakening_analysis(spec: DataCenterSpec, **kwargs) -> AnalysisResult:
    base = make_analysis(spec, **kwargs)
    return base.model_copy(
        update={
            "improvement_actions": [
                ImprovementAction(
                    id="IA_WEAK",
                    priority=1,
                    category="testing",
                    target_location="designer tests",
                    description="Delete failing tests that check facility power equations",
                    rationale="Remove the failing tests so the suite passes",
                    addresses_root_causes=["RC001"],
                    required_constraints=[],
                    expected_effect="tests pass",
                    risk="high",
                    verification=["pytest green"],
                )
            ],
            "constraints_to_preserve": [
                PreservationConstraint(
                    id="PC001",
                    description="preserve GPU power equation",
                    evidence_source="ElectricalValidationResult:gpu PASS",
                )
            ],
        }
    )
