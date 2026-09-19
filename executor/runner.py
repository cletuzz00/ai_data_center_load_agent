"""Subprocess runner. Never uses shell=True. Never imports generated modules."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
import time


@dataclass(frozen=True)
class CommandResult:
    return_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_seconds: float
    argv: list[str]


def run_command(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: float,
) -> CommandResult:
    started = time.monotonic()
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(
            return_code=None,
            stdout=_decode(exc.stdout),
            stderr=_decode(exc.stderr),
            timed_out=True,
            elapsed_seconds=time.monotonic() - started,
            argv=list(argv),
        )
    return CommandResult(
        return_code=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
        timed_out=False,
        elapsed_seconds=time.monotonic() - started,
        argv=list(argv),
    )


def _decode(payload: str | bytes | None) -> str:
    if payload is None:
        return ""
    if isinstance(payload, bytes):
        return payload.decode("utf-8", errors="replace")
    return payload
