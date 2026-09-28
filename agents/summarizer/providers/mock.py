"""Mock Summarizer LLM for offline tests."""

from __future__ import annotations

from agents.summarizer.models import SummarizerGeneration


class MockSummarizerLLM:
    """Deterministic narrative. Optional wrong-candidate prose for authority tests."""

    def __init__(
        self,
        *,
        wrong_selected_candidate_id: str | None = None,
        fail: bool = False,
        fail_message: str = "mock summarizer failure",
    ) -> None:
        self.wrong_selected_candidate_id = wrong_selected_candidate_id
        self.fail = fail
        self.fail_message = fail_message
        self.calls = 0
        self.last_prompt: str | None = None

    def summarize(self, prompt: str) -> SummarizerGeneration:
        self.calls += 1
        self.last_prompt = prompt
        if self.fail:
            raise RuntimeError(self.fail_message)
        wrong = self.wrong_selected_candidate_id
        selection = (
            f"Selected candidate {wrong} (LLM hallucination)."
            if wrong
            else "The selected candidate is the one recorded in selection facts."
        )
        return SummarizerGeneration(
            executive_summary=(
                "Optimization completed. Metrics and selection are taken from "
                "canonical Python facts, not invented by this narrative."
            ),
            request_summary="Request summarized from the canonical specification.",
            optimization_summary="Optimization progress summarized from stop reason and candidate history.",
            selection_summary=selection,
            validation_summary="Validation outcome matches deterministic electrical results.",
            major_improvements=["Iterative candidates improved electrical scores when history supports it."],
            remaining_warnings=["See remaining_warnings from authoritative context."],
            assumptions_and_limitations=[
                "Narrative does not recompute electrical metrics.",
                "Judge findings are advisory only.",
            ],
            artifact_description=(
                "Final package includes generator, load profile, metrics, and validation reports."
            ),
        )
