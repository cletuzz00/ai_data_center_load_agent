"""Deterministic unified diffs between candidates."""

from __future__ import annotations

import difflib


def unified_diff(before: str, after: str, *, from_name: str, to_name: str) -> str:
    before_lines = before.splitlines(keepends=True)
    after_lines = after.splitlines(keepends=True)
    if before_lines and not before_lines[-1].endswith("\n"):
        before_lines[-1] += "\n"
    if after_lines and not after_lines[-1].endswith("\n"):
        after_lines[-1] += "\n"
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_name,
            tofile=to_name,
            lineterm="\n",
        )
    )
