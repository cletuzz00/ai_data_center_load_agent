"""Programmer artifact path tests."""

from __future__ import annotations

from pathlib import Path

from agents.programmer.models import ProgrammerResult
from agents.programmer.storage import write_generation_artifacts


def test_failed_generation_is_not_promoted(tmp_path: Path) -> None:
    result = ProgrammerResult(
        run_id="store",
        generation_id="generation_001",
        status="generation_failed",
        source_code="def broken(",
        output_file="unused",
    )
    write_generation_artifacts(result, "prompt", tmp_path, promote=False)
    root = tmp_path / "store" / "programmer"
    assert (root / "generation_001" / "baseline.py").is_file()
    assert not (root / "baseline.py").exists()
    assert not (root / "latest.json").exists()
