"""Designer storage isolation tests."""

from __future__ import annotations

from pathlib import Path

from agents.designer.models import DesignerResult, GeneratedTestFile, TestPlan
from agents.designer.storage import write_design_artifacts


def test_failed_design_is_not_promoted(tmp_path: Path) -> None:
    result = DesignerResult(
        run_id="store",
        design_id="design_001",
        status="design_failed",
        spec_hash="abc",
        baseline_generation_id="generation_001",
        test_plan=TestPlan(baseline_generation_id="generation_001", spec_hash="abc"),
        prompt_version="designer_v1",
        created_at="2026-01-01T00:00:00+00:00",
    )
    write_design_artifacts(
        result,
        "prompt",
        "{}",
        [GeneratedTestFile(relative_path="tests/conftest.py", content="x = 1\n")],
        tmp_path,
        promote=False,
    )
    root = tmp_path / "store" / "designer"
    assert (root / "design_001" / "tests" / "conftest.py").is_file()
    assert not (root / "latest.json").exists()
