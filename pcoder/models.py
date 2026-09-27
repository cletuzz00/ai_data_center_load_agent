"""Structured PCoder Agent models. Generates improved candidates; does not execute."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PROMPT_VERSION = "pcoder_v1"

PCoderStatus = Literal["generated", "generation_failed", "no_change_required"]
SourceStrategy = Literal["baseline", "previous_candidate"]


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PCoderGeneration(_OpenModel):
    source_code: str = ""
    implemented_actions: list[str] = Field(default_factory=list)
    change_summary: list[str] = Field(default_factory=list)
    preserved_constraints: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ImplementedChange(_StrictModel):
    action_id: str
    description: str = ""
    affected_locations: list[str] = Field(default_factory=list)
    rationale: str = ""
    expected_effect: str = ""


class PCoderResult(_StrictModel):
    run_id: str
    candidate_id: str
    generation_id: str
    status: PCoderStatus
    source_candidate_id: str
    source_candidate_hash: str
    candidate_hash: str | None = None
    spec_hash: str
    analysis_id: str
    source_code: str = ""
    output_file: str | None = None
    diff_path: str | None = None
    changes: list[ImplementedChange] = Field(default_factory=list)
    preserved_constraints: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    model_provider: str | None = None
    model_name: str | None = None
    prompt_version: str = PROMPT_VERSION
    prompt_hash: str | None = None
    generation_attempt: int = 1
    source_strategy: SourceStrategy = "baseline"
    created_at: str
    error_reason: str | None = None
