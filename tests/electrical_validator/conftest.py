"""Shared fixtures for ElectricalValidator tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.validation.validator import ElectricalValidator


@pytest.fixture
def validator(tmp_path: Path) -> ElectricalValidator:
    return ElectricalValidator(runs_dir=tmp_path)
