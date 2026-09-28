"""Restricted subprocess environment. Do not forward secrets."""

from __future__ import annotations

import os
from pathlib import Path

SAFE_PARENT_VARS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")


def repo_root() -> Path:
    from shared.paths import repo_root as _repo_root

    return _repo_root()


def build_safe_env(workspace: Path, *, pythonpath: Path | None = None) -> dict[str, str]:
    """Allowlist-only environment. Never copies API keys or cloud credentials."""
    home = workspace / "home"
    tmp = workspace / "tmp"
    home.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {
        "PYTHONPATH": str(pythonpath or repo_root()),
        "PYTHONUNBUFFERED": "1",
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "TEMP": str(tmp),
        "TMP": str(tmp),
    }
    for name in SAFE_PARENT_VARS:
        value = os.environ.get(name)
        if value:
            env[name] = value
    return env
