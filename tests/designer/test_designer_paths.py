"""Safe-path tests for Designer artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.designer.paths import UnsafeDesignerPathError, safe_relative_path


def test_e_path_traversal_rejected(tmp_path: Path) -> None:
    with pytest.raises(UnsafeDesignerPathError):
        safe_relative_path("../../some_file.py", tmp_path)
    with pytest.raises(UnsafeDesignerPathError):
        safe_relative_path("/absolute/path.py", tmp_path)
    with pytest.raises(UnsafeDesignerPathError):
        safe_relative_path("electrical/gpu.py", tmp_path)


def test_relative_test_path_is_allowed(tmp_path: Path) -> None:
    target = safe_relative_path("tests/conftest.py", tmp_path)
    assert target == (tmp_path / "tests" / "conftest.py").resolve()
