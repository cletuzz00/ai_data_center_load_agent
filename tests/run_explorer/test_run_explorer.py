"""Smoke tests for notebooks/run_explorer (skip when run artifacts are absent)."""

from __future__ import annotations

from pathlib import Path

import pytest

from notebooks.run_explorer import (
    default_run_id,
    format_run_header,
    list_runs,
    load_run,
    plot_candidate_scoreboard,
    plot_gpu_utilization,
    plot_measured_peers,
    plot_power_stack,
    summary_table,
)
from shared.paths import repo_root

RUNS = repo_root() / "runs"
DEMO = RUNS / "demo-100mw"


def test_list_runs_returns_list() -> None:
    runs = list_runs()
    assert isinstance(runs, list)
    assert all(isinstance(name, str) for name in runs)


@pytest.mark.skipif(not DEMO.is_dir(), reason="runs/demo-100mw not present locally")
def test_load_demo_100mw_profile_columns() -> None:
    assert default_run_id() == "demo-100mw"
    bundle = load_run("demo-100mw")
    assert bundle.has_final
    assert bundle.profile is not None
    for col in (
        "time_seconds",
        "total_power_mw",
        "it_power_mw",
        "cooling_power_mw",
        "auxiliary_power_mw",
    ):
        assert col in bundle.profile.columns
    assert "candidate_054" in format_run_header(bundle) or bundle.optimization_summary
    table = summary_table(bundle.metrics, bundle.specification)
    assert not table.empty


@pytest.mark.skipif(not DEMO.is_dir(), reason="runs/demo-100mw not present locally")
def test_plot_helpers_smoke_demo_100mw() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    bundle = load_run("demo-100mw")
    assert bundle.profile is not None
    fig, ax = plt.subplots()
    plot_power_stack(ax, bundle.profile, site_capacity_mw=bundle.site_capacity_mw)
    plt.close(fig)

    if bundle.detailed is not None and "gpu_utilization" in bundle.detailed.columns:
        fig, ax = plt.subplots()
        plot_gpu_utilization(ax, bundle.detailed)
        plt.close(fig)

    if bundle.optimization_summary:
        fig, ax = plt.subplots()
        plot_candidate_scoreboard(ax, bundle.optimization_summary)
        plt.close(fig)

    if bundle.measured_library:
        fig, ax = plt.subplots()
        plot_measured_peers(ax, bundle.measured_library)
        plt.close(fig)


def test_load_missing_run_is_safe(tmp_path: Path) -> None:
    bundle = load_run("does-not-exist", runs_dir=tmp_path)
    assert not bundle.has_final
    assert bundle.profile is None
    assert any("not found" in note for note in bundle.notes)
