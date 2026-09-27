"""Candidate Selector: deterministic eligibility and lexicographic comparison."""

from selection.models import (
    CandidateComparisonRecord,
    CandidateEligibility,
    SelectedCandidate,
    SelectionPolicy,
    SelectionResult,
)
from selection.policy import load_selection_policy, policy_hash
from selection.selector import CandidateSelector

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
