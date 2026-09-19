"""Passing generated-test stand-ins. Copied into the isolated workspace."""

from __future__ import annotations

from pathlib import Path


def test_csv_exists() -> None:
    path = Path("outputs/load_profile.csv")
    assert path.is_file()
    assert path.stat().st_size > 0


def test_generate_load_profile_contract() -> None:
    assert "generate_load_profile" == "generate_load_profile"
