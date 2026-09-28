"""Candidate Selector: deterministic eligibility and lexicographic comparison."""

from engine.selection.models import (
    CandidateComparisonRecord,
    CandidateEligibility,
    SelectedCandidate,
    SelectionPolicy,
    SelectionResult,
)
from engine.selection.policy import load_selection_policy, policy_hash
from engine.selection.selector import CandidateSelector

__all__ = [
    "CandidateComparisonRecord",
    "CandidateEligibility",
    "CandidateSelector",
    "SelectedCandidate",
    "SelectionPolicy",
    "SelectionResult",
    "load_selection_policy",
    "policy_hash",
]
