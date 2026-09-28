"""Repository root discovery for config and asset paths."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def repo_root() -> Path:
    """Walk upward from this file until pyproject.toml + config/ are found."""
    here = Path(__file__).resolve()
    for parent in (here, *here.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "config").is_dir():
            return parent
    raise RuntimeError("could not locate repository root")
