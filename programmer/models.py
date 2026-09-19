"""Structured Programmer Agent inputs and outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


ProgrammerStatus = Literal["generated", "generation_failed"]


class ProgrammerNotReadyError(ValueError):
    """Raised when requirements are not ready for programming."""


class ProgrammerGeneration(_OpenModel):
    source_code: str
    explanation: str = ""
    dependencies: list[str] = Field(default_factory=list)
    assumptions_used: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)
    entrypoint: str = "generate_load_profile"


class ProgrammerResult(_StrictModel):
    run_id: str
    generation_id: str
    status: ProgrammerStatus
    source_code: str
    output_file: str
    model_name: str | None = None
    generation_metadata: dict[str, Any] = Field(default_factory=dict)
    assumptions_used: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    entrypoint: str = "generate_load_profile"
