"""Deterministic Finalizer models. No LLM."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FinalizationStatus = Literal[
    "completed",
    "completed_with_warnings",
    "no_valid_candidate",
    "finalization_failed",
]

EngineeringValidationStatus = Literal["passed", "failed", "unavailable"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FinalArtifact(_StrictModel):
    name: str
    relative_path: str
    artifact_type: str
    sha256: str
    size_bytes: int
    source_artifact: str | None = None
    authoritative: bool = True


class ManifestArtifact(_StrictModel):
    path: str
    sha256: str
    size_bytes: int


class Manifest(_StrictModel):
    run_id: str
    finalization_id: str
    selected_candidate_id: str | None = None
    selected_candidate_hash: str | None = None
    spec_hash: str
    execution_id: str | None = None
    validation_id: str | None = None
    selection_id: str
    optimization_id: str
    engineering_validation_status: EngineeringValidationStatus
    selection_status: str
    selection_reason: str = ""
    model_provenance: dict[str, Any] = Field(default_factory=dict)
    deterministic_components: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ManifestArtifact] = Field(default_factory=list)
    created_at: str


class FinalizationResult(_StrictModel):
    run_id: str
    finalization_id: str
    status: FinalizationStatus
    selected_candidate_id: str | None = None
    selected_candidate_hash: str | None = None
    final_directory: str
    artifacts: list[FinalArtifact] = Field(default_factory=list)
    manifest_path: str | None = None
    engineering_validation_status: EngineeringValidationStatus = "unavailable"
    warnings: list[str] = Field(default_factory=list)
    error_reason: str | None = None
    created_at: str
