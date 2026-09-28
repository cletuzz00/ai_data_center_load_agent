"""Deterministic MockJudgeLLM for offline tests."""

from __future__ import annotations

from agents.judge.models import (
    ImplementationAssessment,
    JudgeIssue,
    JudgeLLMResponse,
    JudgeRecommendation,
    RequirementCoverageAssessment,
    RequirementCoverageItem,
    TestAssessment,
)


def default_successful_response() -> JudgeLLMResponse:
    return JudgeLLMResponse(
        proposed_verdict="acceptable",
        requirement_coverage=RequirementCoverageAssessment(
            items=[
                RequirementCoverageItem(
                    field="pue",
                    status="implemented",
                    evidence="baseline.py uses spec.pue",
                )
            ],
            missing_requirements=[],
            questionable_requirements=[],
        ),
        implementation_assessment=ImplementationAssessment(
            follows_model_contract=True,
            uses_specification_consistently=True,
            workload_model_reasonable=True,
            deterministic_when_required=True,
            unnecessary_hardcoding_detected=False,
            suspicious_shortcuts_detected=False,
            comments=["Uses trusted electrical APIs"],
        ),
        test_assessment=TestAssessment(
            tests_relevant_to_spec=True,
            major_requirements_tested=True,
            important_gaps=[],
            comments=["Tests cover equations and columns"],
        ),
        electrical_comments=["Deterministic validation passed"],
        issues=[],
        strengths=["Clear power chain"],
        recommendations=[],
        confidence=0.85,
    )


class MockJudgeLLM:
    """Offline judge. Uses canned responses when provided."""

    def __init__(
        self,
        canned: list[JudgeLLMResponse] | None = None,
        *,
        raise_error: Exception | None = None,
        raw_malformed: bool = False,
    ) -> None:
        self._canned = list(canned or [])
        self._raise_error = raise_error
        self._raw_malformed = raw_malformed
        self.calls = 0
        self.last_prompt: str | None = None

    def evaluate_candidate(self, prompt: str) -> JudgeLLMResponse:
        self.calls += 1
        self.last_prompt = prompt
        if self._raise_error is not None:
            raise self._raise_error
        if self._raw_malformed:
            raise ValueError("malformed judge LLM output")
        if self._canned:
            return self._canned.pop(0)
        return default_successful_response()
