"""CandidateRecord provenance tests."""

from shared.candidates.record import CandidateRecord


def test_candidate_record_frozen() -> None:
    record = CandidateRecord(
        candidate_id="candidate_001",
        run_id="run1",
        iteration=1,
        candidate_hash="abc",
        spec_hash="def",
        created_at="2026-01-01T00:00:00Z",
    )
    assert record.candidate_id == "candidate_001"
    try:
        record.candidate_id = "x"  # type: ignore[misc]
        raised = False
    except Exception:
        raised = True
    assert raised
