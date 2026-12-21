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


TestFailureOrigin = Literal["test_harness", "assertion", "candidate", "unknown"]


class TestFailure(_StrictModel):
    """One failing test from the JUnit report, with where the error came from.

    origin:
      test_harness  a non-assertion error raised with no candidate frame in the
                    traceback (bad path, missing fixture, wrong column name)
      assertion     an assertion in the test did not hold
      candidate     the traceback passes through the candidate (baseline.py)
      unknown       the report did not contain enough to tell
    """

    __test__ = False  # not a pytest test class

    test_id: str
    kind: Literal["failure", "error"] = "failure"
    error_type: str | None = None
    message: str = ""
    origin: TestFailureOrigin = "unknown"


class SmokeRunResult(_StrictModel):
    """Program-only run of a baseline before any tests exist."""

    run_id: str
    smoke_id: str
    ok: bool
    status: Literal["success", "program_failed", "timeout", "executor_error"]
    program_return_code: int | None = None
    program_stderr: str = ""
    load_profile_path: str | None = None
    missing_columns: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    runtime_seconds: float | None = None
    created_at: str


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
    test_failures: list[TestFailure] = Field(default_factory=list)
    output_artifacts: list[str] = Field(default_factory=list)
    load_profile_path: str | None = None
    runtime_seconds: float | None = None
    timeout_seconds: float
    warnings: list[str] = Field(default_factory=list)
    created_at: str
