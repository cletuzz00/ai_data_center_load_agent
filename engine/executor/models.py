"""Structured CodeExecutor inputs and outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


ExecutionStatus = Literal[
    "success",
    "program_failed",
    "tests_failed",
    "timeout",
    "executor_error",
]


class ExecutionResult(_StrictModel):
    run_id: str
    execution_id: str
    status: ExecutionStatus
    baseline_generation_id: str
    design_id: str
    spec_hash: str
    program_return_code: int | None = None
    program_stdout: str = ""
    program_stderr: str = ""
    test_return_code: int | None = None
    test_stdout: str = ""
    test_stderr: str = ""
    tests_collected: int | None = None
    tests_passed: int | None = None
    tests_failed: int | None = None
    tests_skipped: int | None = None
    output_artifacts: list[str] = Field(default_factory=list)
    load_profile_path: str | None = None
    runtime_seconds: float | None = None
    timeout_seconds: float
    warnings: list[str] = Field(default_factory=list)
    created_at: str
