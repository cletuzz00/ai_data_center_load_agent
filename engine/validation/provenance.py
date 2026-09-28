"""Provenance helpers for ElectricalValidator."""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4


def new_validation_id() -> str:
    return f"validation_{uuid4().hex[:12]}"


def file_sha256(path: Path | str) -> str | None:
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_baseline_path(load_profile_path: str | None) -> Path | None:
    """Infer workspace/baseline.py from outputs/load_profile.csv when present."""
    if not load_profile_path:
        return None
    profile = Path(load_profile_path)
    # .../executions/execution_NNN/workspace/outputs/load_profile.csv
    candidate = profile.parent.parent / "baseline.py"
    if candidate.is_file():
        return candidate
    return None
