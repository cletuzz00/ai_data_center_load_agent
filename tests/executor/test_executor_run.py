"""CodeExecutor run tests C-J. Fixture programs are executed only via subprocess."""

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


def _executor(tmp_path: Path, run_id: str, **overrides: float) -> CodeExecutor:
    payload = {"program_timeout_seconds": 10.0, "test_timeout_seconds": 10.0}
    payload.update(overrides)
    return CodeExecutor(
        runs_dir=str(tmp_path),
        run_id=run_id,
        config=ExecutorConfig.model_validate(payload),
    )


def _ready_artifacts(
    tmp_path: Path,
    run_id: str,
    *,
    baseline_name: str = "ok_baseline.py",
    suite: str = "ok_tests",
):
    spec = ready_spec()
    source = fixture_source(baseline_name)
    baseline = install_programmer_baseline(tmp_path, run_id, source)
    tests = install_designer_tests(tmp_path, run_id, suite)
    programmer = make_programmer(spec, run_id=run_id, output_file=str(baseline), source=source)
    designer = make_designer(spec, run_id=run_id, generated_test_files=tests)
    return spec, programmer, designer, baseline, tests


def test_c_ok_baseline_and_passing_tests(tmp_path: Path) -> None:
    spec, programmer, designer, _, _ = _ready_artifacts(tmp_path, "case-c")
    executor = _executor(tmp_path, "case-c")
    result = executor.execute(spec, programmer, designer)
    assert result.status == "success"
    assert result.program_return_code == 0
    assert result.test_return_code == 0
    assert result.tests_collected == 2
    assert result.tests_passed == 2
    assert result.tests_failed == 0
    assert result.load_profile_path is not None
    assert Path(result.load_profile_path).is_file()
    assert Path(result.load_profile_path).stat().st_size > 0


def test_d_hang_fixture_times_out(tmp_path: Path) -> None:
    spec, programmer, designer, _, _ = _ready_artifacts(
        tmp_path, "case-d", baseline_name="hang_baseline.py"
    )
    executor = _executor(tmp_path, "case-d", program_timeout_seconds=0.5)
    result = executor.execute(spec, programmer, designer)
    assert result.status == "timeout"
    assert result.program_return_code is None
    assert result.test_return_code is None
    assert result.load_profile_path is None


def test_e_failing_baseline(tmp_path: Path) -> None:
    spec, programmer, designer, _, _ = _ready_artifacts(
        tmp_path, "case-e", baseline_name="fail_baseline.py"
    )
    executor = _executor(tmp_path, "case-e")
    result = executor.execute(spec, programmer, designer)
    assert result.status == "program_failed"
    assert result.program_return_code == 2
    assert result.test_return_code is None
    assert "baseline failed" in result.program_stderr


def test_f_zero_exit_without_csv(tmp_path: Path) -> None:
    spec, programmer, designer, _, _ = _ready_artifacts(
        tmp_path, "case-f", baseline_name="no_csv_baseline.py"
    )
    executor = _executor(tmp_path, "case-f")
    result = executor.execute(spec, programmer, designer)
    assert result.status == "program_failed"
    assert result.program_return_code == 0
    assert result.test_return_code is None
    assert result.load_profile_path is None
    assert any("load_profile.csv" in warning for warning in result.warnings)


def test_g_passing_program_failing_tests(tmp_path: Path) -> None:
    spec, programmer, designer, _, _ = _ready_artifacts(
        tmp_path, "case-g", suite="fail_tests"
    )
    executor = _executor(tmp_path, "case-g")
    result = executor.execute(spec, programmer, designer)
    assert result.status == "tests_failed"
    assert result.program_return_code == 0
    assert result.test_return_code != 0
    assert result.tests_failed is not None and result.tests_failed >= 1
    assert result.load_profile_path is not None


def test_h_subprocess_uses_argv_and_no_shell(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    captured: list[dict[str, object]] = []
    real_run = subprocess.run

    def wrapped(argv, *args, **kwargs):
        captured.append({"argv": argv, "shell": kwargs.get("shell", False)})
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr("engine.executor.runner.subprocess.run", wrapped)
    spec, programmer, designer, _, _ = _ready_artifacts(tmp_path, "case-h")
    executor = _executor(tmp_path, "case-h")
    result = executor.execute(spec, programmer, designer)
    assert result.status == "success"
    assert captured
    for call in captured:
        assert isinstance(call["argv"], list)
        assert call["shell"] is False
    assert any("baseline.py" in call["argv"] for call in captured)
    assert any("-m" in call["argv"] and "pytest" in call["argv"] for call in captured)


def test_i_writes_only_under_execution_dir(tmp_path: Path) -> None:
    spec, programmer, designer, baseline, tests = _ready_artifacts(tmp_path, "case-i")
    original_baseline = baseline.read_text(encoding="utf-8")
    original_tests = {path: Path(path).read_text(encoding="utf-8") for path in tests}
    executor = _executor(tmp_path, "case-i")
    result = executor.execute(spec, programmer, designer)
    assert result.status == "success"
    assert baseline.read_text(encoding="utf-8") == original_baseline
    for path, content in original_tests.items():
        assert Path(path).read_text(encoding="utf-8") == content
    execution_root = (tmp_path / "case-i" / "executions" / result.execution_id).resolve()
    for artifact in result.output_artifacts:
        assert Path(artifact).resolve().is_relative_to(execution_root)
    if result.load_profile_path:
        assert Path(result.load_profile_path).resolve().is_relative_to(execution_root)


def test_j_child_env_has_no_openai_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "should-not-leak")
    spec, programmer, designer, _, _ = _ready_artifacts(tmp_path, "case-j")
    executor = _executor(tmp_path, "case-j")
    result = executor.execute(spec, programmer, designer)
    assert result.status == "success"
    assert executor.command_envs
    for env in executor.command_envs:
        assert "OPENAI_API_KEY" not in env
        assert "QWEN_API_KEY" not in env
