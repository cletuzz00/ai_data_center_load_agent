"""Smoke tests for notebooks/eval_explorer (LAST held-out readiness)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from notebooks.eval_explorer import (
    LAST_TARGETS,
    LastTarget,
    pipeline_command,
    readiness_table,
    score_run_against_measured,
    score_summary_table,
    target_readiness,
)
from shared.paths import repo_root

ROOT = repo_root()
HAS_PERLMUTTER_CSV = (ROOT / "datasets/llnl_last/Perlmutter_power_60_sec.csv").is_file()


def test_catalog_has_four_targets() -> None:
    assert len(LAST_TARGETS) == 4
    names = {t.name for t in LAST_TARGETS}
    assert names == {"perlmutter", "cori", "lumi", "hawk"}


def test_pipeline_command_contains_measured_flags() -> None:
    cmd = pipeline_command(LAST_TARGETS[0])
    assert "--measured-dataset" in cmd
    assert "--measured-manifest" in cmd
    assert "--no-measured-library" in cmd
    assert "--run-id eval-perlmutter" in cmd
    assert "Generate a 24-hour electrical load profile" in LAST_TARGETS[0].message
    assert "Scheduling:" not in LAST_TARGETS[0].message
    assert "1,792 GPU nodes" in LAST_TARGETS[0].message


def test_readiness_skips_missing_csv(tmp_path: Path) -> None:
    target = LastTarget(
        dataset_id="last_fake",
        name="fake",
        run_id="eval-fake",
        csv_rel="datasets/llnl_last/missing.csv",
        manifest_rel="datasets/llnl_last/perlmutter/manifest.yaml",
        reference_rel="datasets/llnl_last/perlmutter/reference_spec.yaml",
        site_capacity_mw=1.0,
        target_mw=0.5,
        message="fake",
    )
    result = target_readiness(target, root=tmp_path)
    assert result.status == "skip"
    assert "CSV missing" in result.reason


def test_readiness_skips_incomplete_reference(tmp_path: Path) -> None:
    csv = tmp_path / "trace.csv"
    pd.DataFrame(
        {
            "timestamp_secs": [1_700_000_000, 1_700_000_060],
            "measured_kW": [1000.0, 1100.0],
        }
    ).to_csv(csv, index=False)
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "dataset_id": "last_fake",
                "source_csv": str(csv),
                "format": "last_power_v1",
                "timestep_seconds": 60,
                "split": {
                    "strategy": "chronological",
                    "train_end_exclusive": "2023-12-01T00:00:00",
                },
            }
        ),
        encoding="utf-8",
    )
    reference = tmp_path / "reference_spec.yaml"
    reference.write_text(
        yaml.safe_dump({"dataset_id": "last_fake"}),
        encoding="utf-8",
    )
    target = LastTarget(
        dataset_id="last_fake",
        name="fake",
        run_id="eval-fake",
        csv_rel=csv.name,
        manifest_rel=manifest.name,
        reference_rel=reference.name,
        site_capacity_mw=1.0,
        target_mw=0.5,
        message="fake",
    )
    result = target_readiness(target, root=tmp_path)
    assert result.status == "skip"
    assert "reference_spec incomplete" in result.reason


@pytest.mark.skipif(not HAS_PERLMUTTER_CSV, reason="LAST Perlmutter CSV not present locally")
def test_perlmutter_readiness_ready() -> None:
    perlmutter = next(t for t in LAST_TARGETS if t.name == "perlmutter")
    result = target_readiness(perlmutter)
    assert result.status == "ready"
    table = readiness_table()
    assert "perlmutter" in set(table["name"])


@pytest.mark.skipif(not HAS_PERLMUTTER_CSV, reason="LAST Perlmutter CSV not present locally")
def test_score_pending_without_run(tmp_path: Path) -> None:
    perlmutter = next(t for t in LAST_TARGETS if t.name == "perlmutter")
    score = score_run_against_measured(perlmutter, runs_dir=tmp_path)
    assert score.status == "pending"
    summary = score_summary_table([score])
    assert summary.iloc[0]["status"] == "pending"
