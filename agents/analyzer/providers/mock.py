"""Deterministic MockAnalyzerLLM for offline tests."""

from __future__ import annotations

from agents.analyzer.models import (
    AnalyzerLLMResponse,
    ImprovementAction,
    PreservationConstraint,
    RootCause,
)


def default_repair_response() -> AnalyzerLLMResponse:
    return AnalyzerLLMResponse(
        root_causes=[
            RootCause(
                id="RC001",
                category="capacity",
                severity="critical",
                description=(
                    "Workload generation can drive facility load beyond site capacity "
                    "even though downstream electrical equations may be correct."
                ),
                evidence=[
                    "ElectricalValidationResult:SITE_CAPACITY_EXCEEDED",
                    "peak facility exceeds site_capacity_mw",
                ],
                likely_code_locations=["generate_load_profile", "workload generation"],
                related_violation_codes=["SITE_CAPACITY_EXCEEDED"],
            )
        ],
        improvement_actions=[
            ImprovementAction(
                id="IA001",
                priority=1,
                category="capacity",
                target_location="workload-generation logic",
                description=(
                    "Make workload generation capacity-aware while preserving existing "
                    "GPU/server/facility equations"
                ),
                rationale="Peak facility demand exceeds specified site capacity",
                addresses_root_causes=["RC001"],
                required_constraints=[
                    "preserve GPU power equation",
                    "preserve PUE multiplication",
                ],
                expected_effect="peak facility demand remains within site capacity",
                risk="medium",
                verification=[
                    "SITE_CAPACITY_EXCEEDED disappears",
                    "capacity utilization <= 100%",
                    "GPU/server/PUE/reactive checks remain passing",
                ],
            )
        ],
        constraints_to_preserve=[
            PreservationConstraint(
                id="PC001",
                description="preserve GPU power equation",
                evidence_source="ElectricalValidationResult:gpu PASS",
            ),
            PreservationConstraint(
                id="PC002",
                description="preserve server aggregation",
                evidence_source="ElectricalValidationResult:server PASS",
            ),
        ],
        do_not_change=[
            "generate_load_profile(spec) interface",
            "required DataFrame columns",
            "DataCenterSpec",
            "ElectricalValidator",
        ],
        explanation="Capacity-aware workload fix needed; do not clamp outputs.",
    )


def default_no_change_response() -> AnalyzerLLMResponse:
    return AnalyzerLLMResponse(
        root_causes=[],
        improvement_actions=[],
        constraints_to_preserve=[
            PreservationConstraint(
                id="PC001",
                description="preserve current correct implementation",
                evidence_source="ElectricalValidationResult:passed",
            )
        ],
        do_not_change=["generate_load_profile(spec) interface", "DataCenterSpec"],
        explanation="Candidate is valid; no meaningful changes needed.",
    )


class MockAnalyzerLLM:
    def __init__(
        self,
        canned: list[AnalyzerLLMResponse] | None = None,
        *,
        raise_error: Exception | None = None,
        raw_malformed: bool = False,
        default: AnalyzerLLMResponse | None = None,
    ) -> None:
        self._canned = list(canned or [])
        self._raise_error = raise_error
        self._raw_malformed = raw_malformed
        self._default = default or default_repair_response()
        self.calls = 0
        self.last_prompt: str | None = None

    def analyze(self, prompt: str) -> AnalyzerLLMResponse:
        self.calls += 1
        self.last_prompt = prompt
        if self._raise_error is not None:
            raise self._raise_error
        if self._raw_malformed:
            raise ValueError("malformed analyzer LLM output")
        if self._canned:
            return self._canned.pop(0)
        return self._default
