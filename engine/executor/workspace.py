"""Isolated execution workspace. Copy approved artifacts; never execute from originals."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from engine.executor.models import ExecutionResult
from agents.requirements.storage import run_directory

EXECUTIONS_DIRNAME = "executions"
WORKSPACE_DIRNAME = "workspace"
OUTPUTS_DIRNAME = "outputs"
LOGS_DIRNAME = "logs"
BASELINE_FILENAME = "baseline.py"
SPEC_FILENAME = "spec.json"
LOAD_PROFILE_RELATIVE = Path(OUTPUTS_DIRNAME) / "load_profile.csv"
MANIFEST_FILENAME = "artifact_manifest.json"
RESULT_FILENAME = "execution_result.json"


@dataclass(frozen=True)
class ExecutionPaths:
    execution_id: str
    execution_dir: Path
    workspace_dir: Path
    outputs_dir: Path
    logs_dir: Path
    baseline_path: Path
    spec_path: Path
    tests_dir: Path
    load_profile_path: Path
    junit_path: Path


def executions_root(runs_dir: Path | str, run_id: str) -> Path:
    path = run_directory(runs_dir, run_id) / EXECUTIONS_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def next_execution_id(runs_dir: Path | str, run_id: str) -> str:
    root = executions_root(runs_dir, run_id)
    numbers: list[int] = []
    for path in root.glob("execution_*"):
        suffix = path.name.removeprefix("execution_")
        if suffix.isdigit():
            numbers.append(int(suffix))
    return f"execution_{max(numbers, default=0) + 1:03d}"


def execution_paths(runs_dir: Path | str, run_id: str, execution_id: str) -> ExecutionPaths:
    execution_dir = (executions_root(runs_dir, run_id) / execution_id).resolve()
    workspace_dir = execution_dir / WORKSPACE_DIRNAME
    outputs_dir = workspace_dir / OUTPUTS_DIRNAME
    logs_dir = execution_dir / LOGS_DIRNAME
    return ExecutionPaths(
        execution_id=execution_id,
        execution_dir=execution_dir,
        workspace_dir=workspace_dir,
        outputs_dir=outputs_dir,
        logs_dir=logs_dir,
        baseline_path=workspace_dir / BASELINE_FILENAME,
        spec_path=workspace_dir / SPEC_FILENAME,
        tests_dir=workspace_dir / "tests",
        load_profile_path=workspace_dir / LOAD_PROFILE_RELATIVE,
        junit_path=logs_dir / "junit.xml",
    )


def prepare_workspace(
    paths: ExecutionPaths,
    *,
    baseline_source: str,
    spec_json: str,
    test_files: list[Path],
) -> None:
    paths.workspace_dir.mkdir(parents=True, exist_ok=True)
    paths.outputs_dir.mkdir(parents=True, exist_ok=True)
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    paths.tests_dir.mkdir(parents=True, exist_ok=True)
    paths.baseline_path.write_text(baseline_source, encoding="utf-8")
    paths.spec_path.write_text(spec_json, encoding="utf-8")
    for source in test_files:
        target = paths.workspace_dir / workspace_test_relative(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def workspace_test_relative(source: Path) -> Path:
    parts = source.parts
    if "tests" in parts:
        index = parts.index("tests")
        return Path(*parts[index:])
    return Path("tests") / source.name


def is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def is_accepted_output(path: Path, execution_dir: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    return is_under(path, execution_dir)


def write_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_output_artifacts(paths: ExecutionPaths) -> list[dict[str, object]]:
    files: list[dict[str, object]] = []
    candidates: list[Path] = []
    if paths.outputs_dir.is_dir():
        candidates.extend(p for p in paths.outputs_dir.rglob("*") if p.is_file())
    if paths.junit_path.is_file():
        candidates.append(paths.junit_path)
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not is_under(resolved, paths.execution_dir):
            continue
        seen.add(resolved)
        files.append(
            {
                "path": str(resolved.relative_to(paths.execution_dir.resolve())),
                "size_bytes": resolved.stat().st_size,
                "sha256": file_sha256(resolved),
            }
        )
    files.sort(key=lambda item: str(item["path"]))
    return files


def write_manifest(paths: ExecutionPaths, files: list[dict[str, object]]) -> Path:
    payload = {"execution_id": paths.execution_id, "files": files}
    target = paths.execution_dir / MANIFEST_FILENAME
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def write_execution_result(paths: ExecutionPaths, result: ExecutionResult) -> Path:
    target = paths.execution_dir / RESULT_FILENAME
    target.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return target
