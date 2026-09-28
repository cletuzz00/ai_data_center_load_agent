"""Canonical immutable candidate provenance record."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class CandidateRecord(BaseModel):
    """Immutable identity/provenance for one candidate source artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str
    run_id: str
    iteration: int
    source_candidate_id: str | None = None
    source_candidate_hash: str | None = None
    candidate_hash: str
    spec_hash: str
    objective_hash: str | None = None
    analysis_id: str | None = None
    generation_id: str | None = None
    generation_strategy: str | None = None
    artifact_path: str | None = None
    provider: str | None = None
    model: str | None = None
    created_at: str
