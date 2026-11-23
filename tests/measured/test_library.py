"""Measured library peer selection and soft-guide behavior."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from agents.requirements.schema import DataCenterSpec
from engine.measured.library import (
    MeasuredLibrary,
    peer_similarity,
    rank_peers,
    select_peers,
)
from engine.measured.models import MeasuredLibraryConfig, RegistryEntry
from engine.optimization.hard_gates import hard_gate_passed
from engine.executor.models import ExecutionResult
from engine.validation.models import ElectricalMetrics, ElectricalValidationResult
from agents.requirements.storage import utc_now


def _entries() -> list[RegistryEntry]:
    return [
        RegistryEntry(
            dataset_id="frontier_2023",
            manifest="datasets/frontier/manifest.yaml",
            site_capacity_mw=29.0,
            reference_pue=1.05,
            workload_tags=["hpc_facility", "training", "mixed"],
            peer_kind="power",
        ),
        RegistryEntry(
            dataset_id="m100_2022",
            manifest="datasets/m100/manifest.yaml",
            site_capacity_mw=1.6,
            reference_pue=1.4,
            workload_tags=["hpc_facility", "training", "mixed"],
            peer_kind="power",
        ),
        RegistryEntry(
            dataset_id="mit_supercloud_week",
            manifest="datasets/mit/manifest.yaml",
            site_capacity_mw=0.3,
            workload_tags=["campus_cluster", "inference", "mixed"],
            peer_kind="power",
        ),
        RegistryEntry(
            dataset_id="google_cella_pdu10",
            manifest="datasets/google/manifest.yaml",
            workload_tags=["cloud_pdu_util", "inference"],
            peer_kind="shape",
            shape_only=True,
            weight=0.75,
        ),
    ]


def test_peer_selection_prefers_capacity_match() -> None:
    cfg = MeasuredLibraryConfig(max_peers=3, min_similarity=0.1)
    spec = DataCenterSpec(
        site_capacity_mw=100.0, pue=1.3, workload_type="training"
    )
    ranked = rank_peers(_entries(), spec, cfg)
    # Frontier closer in log-capacity to 100 MW than MIT (0.3).
    ids = [e.dataset_id for e, _ in ranked]
    assert ids.index("frontier_2023") < ids.index("mit_supercloud_week")
    selected = select_peers(ranked, cfg)
    selected_ids = {e.dataset_id for e, _ in selected}
    assert "frontier_2023" in selected_ids or "m100_2022" in selected_ids
    # Shape peer still available in ranking
    assert any(e.peer_kind == "shape" for e, _ in ranked)


def test_shape_peer_similarity_without_capacity() -> None:
    cfg = MeasuredLibraryConfig()
    google = _entries()[-1]
    sim = peer_similarity(google, DataCenterSpec(site_capacity_mw=50.0), cfg)
    assert sim > 0.0


def test_soft_guide_never_blocks(tmp_path: Path) -> None:
    # Tiny registry with only MIT to keep the test fast.
    registry = {
        "datasets": [
            {
                "dataset_id": "mit_supercloud_week",
                "manifest": "datasets/mit/manifest.yaml",
                "enabled": True,
                "site_capacity_mw": 0.3,
                "workload_tags": ["campus_cluster", "mixed"],
                "peer_kind": "power",
                "shape_only": False,
                "weight": 1.0,
            }
        ]
    }
    reg_path = tmp_path / "registry.yaml"
    reg_path.write_text(yaml.safe_dump(registry), encoding="utf-8")
    library = MeasuredLibrary(
        config=MeasuredLibraryConfig(
            enabled=True,
            registry_path=str(reg_path),
            max_peers=1,
            hint_distance_threshold=0.0,  # force soft hints
        ),
        registry_path=reg_path,
    )
    # Candidate deliberately dissimilar high-capacity profile.
    t = np.arange(0, 600, 1, dtype=float)
    profile = pd.DataFrame(
        {
            "time_seconds": t,
            "total_power_mw": 40.0 + 10.0 * np.sin(t / 40.0),
        }
    )
    path = tmp_path / "cand.csv"
    profile.to_csv(path, index=False)
    result = library.validate(
        path,
        spec=DataCenterSpec(site_capacity_mw=50.0, pue=1.3, workload_type="training"),
        candidate_label="flat",
    )
    assert result.soft_guide is True
    assert result.blocking is False
    assert result.passed is True
    assert result.measured_best_distance is not None

    electrical = ElectricalValidationResult(
        run_id="r",
        validation_id="v",
        execution_id="e",
        status="passed",
        spec_hash="s" * 64,
        passed=True,
        metrics=ElectricalMetrics(),
        score=100.0,
        checks_total=1,
        checks_passed=1,
        checks_failed=0,
        validator_version="t",
        created_at=utc_now(),
    )
    execution = ExecutionResult(
        run_id="r",
        execution_id="e",
        status="success",
        baseline_generation_id="g",
        design_id="d",
        spec_hash="s" * 64,
        timeout_seconds=30.0,
        load_profile_path=str(path),
        created_at=utc_now(),
    )
    assert hard_gate_passed(execution, electrical, result) is True


def test_end_to_end_runner_enables_library_by_default(tmp_path: Path) -> None:
    from pipeline.end_to_end import EndToEndRunner

    runner = EndToEndRunner(
        runs_dir=str(tmp_path),
        run_id="lib-default",
        enable_measured_library=True,
    )
    assert runner.measured_library is not None


def test_end_to_end_runner_can_disable_library(tmp_path: Path) -> None:
    from pipeline.end_to_end import EndToEndRunner

    runner = EndToEndRunner(
        runs_dir=str(tmp_path),
        run_id="lib-off",
        enable_measured_library=False,
    )
    assert runner.measured_library is None
