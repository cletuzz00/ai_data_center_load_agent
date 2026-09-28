"""CodeExecutor precondition tests A-B. No subprocess on failure."""

from __future__ import annotations

from pathlib import Path

from engine.executor.config import ExecutorConfig
from engine.executor.executor import CodeExecutor
from tests.executor.helpers import (
    fixture_source,
    install_designer_tests,
    install_programmer_baseline,
    make_designer,
    make_programmer,
    ready_spec,
)


def _executor(tmp_path: Path, run_id: str) -> CodeExecutor:
    return CodeExecutor(
        runs_dir=str(tmp_path),
        run_id=run_id,
        config=ExecutorConfig(program_timeout_seconds=5, test_timeout_seconds=5),
    )


def test_a_programmer_not_generated(tmp_path: Path) -> None:
    spec = ready_spec()
    run_id = "case-a"
    source = fixture_source("ok_baseline.py")
    baseline = install_programmer_baseline(tmp_path, run_id, source)
    tests = install_designer_tests(tmp_path, run_id, "ok_tests")
    executor = _executor(tmp_path, run_id)
    result = executor.execute(
        spec,
        make_programmer(spec, run_id=run_id, output_file=str(baseline), source=source, status="generation_failed"),
        make_designer(spec, run_id=run_id, generated_test_files=tests),
    )
    assert result.status == "executor_error"
    assert executor.commands == []
    assert result.program_return_code is None
    assert result.test_return_code is None


def test_b_spec_hash_mismatch(tmp_path: Path) -> None:
    spec = ready_spec()
    run_id = "case-b"
    source = fixture_source("ok_baseline.py")
    baseline = install_programmer_baseline(tmp_path, run_id, source)
    tests = install_designer_tests(tmp_path, run_id, "ok_tests")
    programmer = make_programmer(spec, run_id=run_id, output_file=str(baseline), source=source)
    programmer.generation_metadata["spec_hash"] = "not-the-hash"
    executor = _executor(tmp_path, run_id)
    result = executor.execute(
        spec,
        programmer,
        make_designer(spec, run_id=run_id, generated_test_files=tests),
    )
    assert result.status == "executor_error"
    assert executor.commands == []
    assert "spec_hash does not match ProgrammerResult" in result.warnings
