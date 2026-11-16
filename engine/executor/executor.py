"""Deterministic CodeExecutor. Subprocess only. No LLM. No electrical validation."""

from __future__ import annotations

import ast
import sys
import time
from pathlib import Path
from uuid import uuid4

from agents.designer.models import DesignerResult
from engine.executor.config import ExecutorConfig, load_executor_config
from engine.executor.environment import build_safe_env, repo_root
from engine.executor.models import (
    ExecutionResult,
    ExecutionStatus,
    SmokeRunResult,
    TestFailure,
)
from engine.executor.reports import parse_test_failures, resolve_test_counts
from engine.executor.runner import CommandResult, run_command
from engine.executor.workspace import (
    collect_output_artifacts,
    execution_paths,
    is_accepted_output,
    is_under,
    next_execution_id,
    prepare_workspace,
    write_execution_result,
    write_log,
    write_manifest,
)
from agents.programmer.contracts import REQUIRED_COLUMNS
from agents.programmer.fingerprint import spec_hash
from agents.programmer.models import ProgrammerResult
from agents.requirements.schema import DataCenterSpec
from agents.requirements.storage import append_history, run_directory, utc_now

EVENT_SMOKE_RUN_FINISHED = "BASELINE_SMOKE_RUN_FINISHED"
EVENT_EXECUTOR_STARTED = "EXECUTOR_STARTED"
EVENT_EXECUTOR_WORKSPACE_PREPARED = "EXECUTOR_WORKSPACE_PREPARED"
EVENT_PROGRAM_EXECUTED = "PROGRAM_EXECUTED"
EVENT_TESTS_EXECUTED = "TESTS_EXECUTED"
EVENT_EXECUTOR_FINISHED = "EXECUTOR_FINISHED"
EVENT_EXECUTOR_FAILED = "EXECUTOR_FAILED"

PROGRAM_OUTPUT_RELATIVE = "outputs/load_profile.csv"


class CodeExecutor:
    def __init__(
        self,
        runs_dir: str = "runs",
        run_id: str | None = None,
        *,
        config: ExecutorConfig | None = None,
        config_path: Path | str | None = None,
        pythonpath: Path | str | None = None,
    ) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id or uuid4().hex
        self.config = config or load_executor_config(config_path)
        self.pythonpath = Path(pythonpath) if pythonpath is not None else repo_root()
        self.commands: list[list[str]] = []
        self.command_envs: list[dict[str, str]] = []

    def execute(
        self,
        spec: DataCenterSpec,
        programmer_result: ProgrammerResult,
        designer_result: DesignerResult,
        *,
        candidate_source: str | None = None,
        candidate_id: str = "baseline",
    ) -> ExecutionResult:
        started = time.monotonic()
        execution_id = next_execution_id(self.runs_dir, self.run_id)
        paths = execution_paths(self.runs_dir, self.run_id, execution_id)
        paths.execution_dir.mkdir(parents=True, exist_ok=True)
        paths.logs_dir.mkdir(parents=True, exist_ok=True)
        digest = spec_hash(spec)
        revision = int(programmer_result.generation_metadata.get("spec_revision", 0))
        program_source = (
            candidate_source
            if candidate_source is not None
            else _baseline_source(programmer_result)
        )
        self._history(
            EVENT_EXECUTOR_STARTED,
            {
                "execution_id": execution_id,
                "spec_hash": digest,
                "baseline_generation_id": programmer_result.generation_id,
                "design_id": designer_result.design_id,
                "candidate_id": candidate_id,
            },
            revision,
        )

        reasons = self._precondition_errors(
            spec,
            programmer_result,
            designer_result,
            program_source,
        )
        if reasons:
            result = self._result(
                execution_id=execution_id,
                status="executor_error",
                programmer_result=programmer_result,
                designer_result=designer_result,
                spec_hash=digest,
                warnings=reasons,
                runtime_seconds=time.monotonic() - started,
            )
            write_execution_result(paths, result)
            self._history(
                EVENT_EXECUTOR_FAILED,
                {"execution_id": execution_id, "status": result.status, "reasons": reasons},
                revision,
            )
            return result

        test_files = [Path(item) for item in designer_result.generated_test_files]
        prepare_workspace(
            paths,
            baseline_source=program_source,
            spec_json=spec.model_dump_json(indent=2),
            test_files=test_files,
        )
        self._history(
            EVENT_EXECUTOR_WORKSPACE_PREPARED,
            {"execution_id": execution_id, "workspace": str(paths.workspace_dir)},
            revision,
        )

        env = build_safe_env(paths.workspace_dir, pythonpath=self.pythonpath)
        program = self._run(
            [
                sys.executable,
                "baseline.py",
                "--spec",
                "spec.json",
                "--output",
                PROGRAM_OUTPUT_RELATIVE,
            ],
            cwd=paths.workspace_dir,
            env=env,
            timeout_seconds=self.config.program_timeout_seconds,
        )
        write_log(paths.logs_dir / "program_stdout.txt", program.stdout)
        write_log(paths.logs_dir / "program_stderr.txt", program.stderr)
        self._history(
            EVENT_PROGRAM_EXECUTED,
            {
                "execution_id": execution_id,
                "return_code": program.return_code,
                "timed_out": program.timed_out,
            },
            revision,
        )

        if program.timed_out:
            result = self._finish(
                paths,
                started,
                programmer_result,
                designer_result,
                digest,
                status="timeout",
                program=program,
                warnings=["program execution timed out"],
            )
            self._history(
                EVENT_EXECUTOR_FAILED,
                {"execution_id": execution_id, "status": "timeout", "phase": "program"},
                revision,
            )
            return result

        if program.return_code != 0:
            result = self._finish(
                paths,
                started,
                programmer_result,
                designer_result,
                digest,
                status="program_failed",
                program=program,
                warnings=[f"baseline.py exited with return code {program.return_code}"],
            )
            self._history(
                EVENT_EXECUTOR_FAILED,
                {"execution_id": execution_id, "status": "program_failed"},
                revision,
            )
            return result

        if not is_accepted_output(paths.load_profile_path, paths.execution_dir):
            result = self._finish(
                paths,
                started,
                programmer_result,
                designer_result,
                digest,
                status="program_failed",
                program=program,
                warnings=["outputs/load_profile.csv is missing, empty, or outside the execution directory"],
            )
            self._history(
                EVENT_EXECUTOR_FAILED,
                {"execution_id": execution_id, "status": "program_failed", "reason": "missing_csv"},
                revision,
            )
            return result

        tests = self._run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/",
                f"--junitxml={paths.junit_path}",
                "--rootdir",
                ".",
            ],
            cwd=paths.workspace_dir,
            env=env,
            timeout_seconds=self.config.test_timeout_seconds,
        )
        write_log(paths.logs_dir / "test_stdout.txt", tests.stdout)
        write_log(paths.logs_dir / "test_stderr.txt", tests.stderr)
        counts = resolve_test_counts(paths.junit_path, tests.stdout, tests.stderr)
        self._history(
            EVENT_TESTS_EXECUTED,
            {
                "execution_id": execution_id,
                "return_code": tests.return_code,
                "timed_out": tests.timed_out,
                "tests_passed": counts.passed,
                "tests_failed": counts.failed,
            },
            revision,
        )

        if tests.timed_out:
            status: ExecutionStatus = "timeout"
            warnings = ["pytest execution timed out"]
        elif tests.return_code != 0:
            status = "tests_failed"
            warnings = [f"pytest exited with return code {tests.return_code}"]
        else:
            status = "success"
            warnings = []

        result = self._finish(
            paths,
            started,
            programmer_result,
            designer_result,
            digest,
            status=status,
            program=program,
            tests=tests,
            warnings=warnings,
        )
        event = EVENT_EXECUTOR_FINISHED if status == "success" else EVENT_EXECUTOR_FAILED
        self._history(
            event,
            {"execution_id": execution_id, "status": status, "return_code": tests.return_code},
            revision,
        )
        return result

    def smoke_run(
        self,
        spec: DataCenterSpec,
        programmer_result: ProgrammerResult,
    ) -> SmokeRunResult:
        """Run the baseline program alone, before any tests exist.

        Catches a baseline that crashes or writes no usable CSV early, so the
        traceback can go back to the Programmer instead of into the optimization
        loop. Does not run tests and does not decide electrical validity.
        """
        started = time.monotonic()
        smoke_dir = self._next_smoke_dir()
        workspace = smoke_dir / "workspace"
        output_path = workspace / PROGRAM_OUTPUT_RELATIVE
        revision = int(programmer_result.generation_metadata.get("spec_revision", 0))
        source = _baseline_source(programmer_result)

        def finish(
            status: str,
            *,
            reasons: list[str],
            program: CommandResult | None = None,
            missing: list[str] | None = None,
        ) -> SmokeRunResult:
            ok = status == "success"
            result = SmokeRunResult(
                run_id=self.run_id,
                smoke_id=smoke_dir.name,
                ok=ok,
                status=status,  # type: ignore[arg-type]
                program_return_code=None if program is None else program.return_code,
                program_stderr=_truncate(
                    program.stderr if program else "", self.config.max_log_chars
                ),
                load_profile_path=str(output_path) if ok else None,
                missing_columns=list(missing or []),
                reasons=reasons,
                runtime_seconds=time.monotonic() - started,
                created_at=utc_now(),
            )
            (smoke_dir / "smoke_result.json").write_text(
                result.model_dump_json(indent=2), encoding="utf-8"
            )
            self._history(
                EVENT_SMOKE_RUN_FINISHED,
                {
                    "smoke_id": result.smoke_id,
                    "baseline_generation_id": programmer_result.generation_id,
                    "status": result.status,
                    "reasons": reasons,
                },
                revision,
            )
            return result

        if not source.strip():
            return finish("executor_error", reasons=["baseline source is empty"])
        try:
            ast.parse(source)
        except SyntaxError as exc:
            return finish(
                "executor_error",
                reasons=[f"baseline source is not valid Python: {exc}"],
            )

        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "outputs").mkdir(parents=True, exist_ok=True)
        (workspace / "baseline.py").write_text(source, encoding="utf-8")
        (workspace / "spec.json").write_text(
            spec.model_dump_json(indent=2), encoding="utf-8"
        )
        env = build_safe_env(workspace, pythonpath=self.pythonpath)
        program = self._run(
            [
                sys.executable,
                "baseline.py",
                "--spec",
                "spec.json",
                "--output",
                PROGRAM_OUTPUT_RELATIVE,
            ],
            cwd=workspace,
            env=env,
            timeout_seconds=self.config.program_timeout_seconds,
        )
        write_log(smoke_dir / "logs" / "program_stdout.txt", program.stdout)
        write_log(smoke_dir / "logs" / "program_stderr.txt", program.stderr)
        if program.timed_out:
            return finish(
                "timeout", reasons=["program execution timed out"], program=program
            )
        if program.return_code != 0:
            return finish(
                "program_failed",
                reasons=[f"baseline.py exited with return code {program.return_code}"],
                program=program,
            )
        if not is_accepted_output(output_path, smoke_dir):
            return finish(
                "program_failed",
                reasons=["outputs/load_profile.csv is missing or empty"],
                program=program,
            )
        header = output_path.read_text(encoding="utf-8").splitlines()[:1]
        columns = [c.strip() for c in header[0].split(",")] if header else []
        missing = [c for c in REQUIRED_COLUMNS if c not in columns]
        if missing:
            return finish(
                "program_failed",
                reasons=[
                    "load_profile.csv is missing required columns: "
                    + ", ".join(missing)
                ],
                program=program,
                missing=missing,
            )
        return finish("success", reasons=[], program=program)

    def _next_smoke_dir(self) -> Path:
        root = run_directory(self.runs_dir, self.run_id) / "smoke"
        root.mkdir(parents=True, exist_ok=True)
        numbers = [
            int(path.name.removeprefix("smoke_"))
            for path in root.glob("smoke_*")
            if path.name.removeprefix("smoke_").isdigit()
        ]
        target = (root / f"smoke_{max(numbers, default=0) + 1:03d}").resolve()
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _run(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_seconds: float,
    ) -> CommandResult:
        self.commands.append(list(argv))
        self.command_envs.append(dict(env))
        return run_command(argv, cwd=cwd, env=env, timeout_seconds=timeout_seconds)

    def _precondition_errors(
        self,
        spec: DataCenterSpec,
        programmer_result: ProgrammerResult,
        designer_result: DesignerResult,
        source: str | None = None,
    ) -> list[str]:
        reasons: list[str] = []
        digest = spec_hash(spec)
        if programmer_result.status != "generated":
            reasons.append("ProgrammerResult.status is not generated")
        if designer_result.status != "designed":
            reasons.append("DesignerResult.status is not designed")
        recorded = programmer_result.generation_metadata.get("spec_hash")
        if recorded != digest:
            reasons.append("spec_hash does not match ProgrammerResult")
        if designer_result.spec_hash != digest:
            reasons.append("spec_hash does not match DesignerResult")
        if source is None:
            source = _baseline_source(programmer_result)
        if not source.strip():
            reasons.append("baseline source is empty")
        else:
            try:
                ast.parse(source)
            except SyntaxError as exc:
                reasons.append(f"baseline source is not valid Python: {exc}")
        if not designer_result.generated_test_files:
            reasons.append("no generated test files")
        run_root = (Path(self.runs_dir) / self.run_id).resolve()
        output_file = Path(programmer_result.output_file)
        if programmer_result.output_file and output_file.exists() and not is_under(output_file, run_root):
            reasons.append("baseline path is not under the run directory")
        for raw in designer_result.generated_test_files:
            path = Path(raw)
            if not path.is_file():
                reasons.append(f"generated test file is missing: {raw}")
                continue
            if not is_under(path, run_root):
                reasons.append(f"generated test path is not under the run directory: {raw}")
                continue
            if path.suffix == ".py":
                try:
                    ast.parse(path.read_text(encoding="utf-8"))
                except SyntaxError as exc:
                    reasons.append(f"invalid Python syntax in {raw}: {exc}")
        return reasons

    def _finish(
        self,
        paths,
        started: float,
        programmer_result: ProgrammerResult,
        designer_result: DesignerResult,
        digest: str,
        *,
        status: ExecutionStatus,
        program: CommandResult,
        tests: CommandResult | None = None,
        warnings: list[str],
    ) -> ExecutionResult:
        files = collect_output_artifacts(paths)
        write_manifest(paths, files)
        load_profile = (
            str(paths.load_profile_path)
            if is_accepted_output(paths.load_profile_path, paths.execution_dir)
            else None
        )
        counts = (
            resolve_test_counts(paths.junit_path, tests.stdout, tests.stderr)
            if tests is not None
            else None
        )
        result = self._result(
            execution_id=paths.execution_id,
            status=status,
            programmer_result=programmer_result,
            designer_result=designer_result,
            spec_hash=digest,
            program=program,
            tests=tests,
            tests_collected=counts.collected if counts else None,
            tests_passed=counts.passed if counts else None,
            tests_failed=counts.failed if counts else None,
            tests_skipped=counts.skipped if counts else None,
            test_failures=(
                [
                    TestFailure(
                        test_id=item.test_id,
                        kind=item.kind,  # type: ignore[arg-type]
                        error_type=item.error_type,
                        message=item.message,
                        origin=item.origin,  # type: ignore[arg-type]
                    )
                    for item in parse_test_failures(paths.junit_path)
                ]
                if tests is not None
                else []
            ),
            output_artifacts=[str(paths.execution_dir / item["path"]) for item in files],
            load_profile_path=load_profile,
            warnings=warnings,
            runtime_seconds=time.monotonic() - started,
        )
        write_execution_result(paths, result)
        return result

    def _result(
        self,
        *,
        execution_id: str,
        status: ExecutionStatus,
        programmer_result: ProgrammerResult,
        designer_result: DesignerResult,
        spec_hash: str,
        program: CommandResult | None = None,
        tests: CommandResult | None = None,
        tests_collected: int | None = None,
        tests_passed: int | None = None,
        tests_failed: int | None = None,
        tests_skipped: int | None = None,
        test_failures: list[TestFailure] | None = None,
        output_artifacts: list[str] | None = None,
        load_profile_path: str | None = None,
        warnings: list[str],
        runtime_seconds: float,
    ) -> ExecutionResult:
        limit = self.config.max_log_chars
        return ExecutionResult(
            run_id=self.run_id,
            execution_id=execution_id,
            status=status,
            baseline_generation_id=programmer_result.generation_id,
            design_id=designer_result.design_id,
            spec_hash=spec_hash,
            program_return_code=None if program is None else program.return_code,
            program_stdout=_truncate(program.stdout if program else "", limit),
            program_stderr=_truncate(program.stderr if program else "", limit),
            test_return_code=None if tests is None else tests.return_code,
            test_stdout=_truncate(tests.stdout if tests else "", limit),
            test_stderr=_truncate(tests.stderr if tests else "", limit),
            tests_collected=tests_collected,
            tests_passed=tests_passed,
            tests_failed=tests_failed,
            tests_skipped=tests_skipped,
            test_failures=test_failures or [],
            output_artifacts=output_artifacts or [],
            load_profile_path=load_profile_path,
            runtime_seconds=runtime_seconds,
            timeout_seconds=self.config.program_timeout_seconds,
            warnings=warnings,
            created_at=utc_now(),
        )

    def _history(self, event: str, payload: dict, revision: int) -> None:
        append_history(self.runs_dir, self.run_id, event, payload, revision)


def _baseline_source(programmer_result: ProgrammerResult) -> str:
    if programmer_result.source_code.strip():
        return programmer_result.source_code
    path = Path(programmer_result.output_file)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return programmer_result.source_code


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]..."
