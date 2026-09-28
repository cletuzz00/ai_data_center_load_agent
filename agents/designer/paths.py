"""Safe path resolution for Designer-generated files."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

FORBIDDEN_ROOTS = (
    "electrical",
    "requirements",
    "programmer",
    "validation",
    "config",
    "agents",
)


class UnsafeDesignerPathError(ValueError):
    """Raised when a generated path would escape the design directory."""


def safe_relative_path(relative_path: str, design_root: Path) -> Path:
    """Resolve relative_path under design_root or raise UnsafeDesignerPathError."""
    if not relative_path or relative_path.strip() != relative_path:
        raise UnsafeDesignerPathError(f"invalid relative path: {relative_path!r}")
    candidate = PurePosixPath(relative_path.replace("\\", "/"))
    if candidate.is_absolute() or relative_path.startswith(("/", "\\")):
        raise UnsafeDesignerPathError(f"absolute paths are not allowed: {relative_path}")
    if ".." in candidate.parts or candidate.parts == ():
        raise UnsafeDesignerPathError(f"path traversal is not allowed: {relative_path}")
    if candidate.parts[0] in FORBIDDEN_ROOTS:
        raise UnsafeDesignerPathError(f"trusted directory is not writable: {relative_path}")
    if candidate.parts[0] == "tests" and len(candidate.parts) == 1:
        raise UnsafeDesignerPathError("cannot overwrite the trusted tests root")

    root = design_root.resolve()
    target = (root / Path(*candidate.parts)).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise UnsafeDesignerPathError(f"path escapes design directory: {relative_path}") from exc
    return target
