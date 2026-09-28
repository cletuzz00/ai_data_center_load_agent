"""Lightweight static checks for generated candidates. No execution."""

from __future__ import annotations

import ast

from agents.pcoder.policy import source_contains_prohibited
from agents.programmer.contracts import REQUIRED_ENTRYPOINT


class StaticCheckError(ValueError):
    """Raised when a static check fails."""


def check_candidate_source(source_code: str) -> list[str]:
    """Return warnings. Raise StaticCheckError on hard failures."""
    warnings: list[str] = []
    if not source_code.strip():
        raise StaticCheckError("source is empty")

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        raise StaticCheckError(f"syntax error: {exc}") from exc

    has_entrypoint = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == REQUIRED_ENTRYPOINT:
            has_entrypoint = True
            break
    if not has_entrypoint:
        raise StaticCheckError(f"missing required entrypoint: {REQUIRED_ENTRYPOINT}")

    prohibited = source_contains_prohibited(source_code)
    if prohibited is not None:
        raise StaticCheckError(prohibited)

    # Soft: encourage required column string literals.
    from agents.programmer.contracts import REQUIRED_COLUMNS

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in source_code]
    if missing_cols:
        warnings.append(
            "source does not literally mention columns: " + ", ".join(missing_cols)
        )
    return warnings
