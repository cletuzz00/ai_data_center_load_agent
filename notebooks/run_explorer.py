"""Load and plot artifacts from runs/<run_id>/final/ for notebook exploration."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from shared.paths import repo_root

PRIMARY_POWER_COLS = (
    "total_power_mw",
    "it_power_mw",
    "cooling_power_mw",
    "auxiliary_power_mw",
)


@dataclass
class RunBundle:
    """Optional artifacts for one pipeline run."""

    run_id: str
    run_dir: Path
    final_dir: Path | None = None
    profile: pd.DataFrame | None = None
    detailed: pd.DataFrame | None = None
    metrics: dict[str, Any] | None = None
    specification: dict[str, Any] | None = None
    optimization_summary: dict[str, Any] | None = None
    measured_library: dict[str, Any] | None = None
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def has_final(self) -> bool:
        return self.final_dir is not None and self.final_dir.is_dir()

    @property
    def site_capacity_mw(self) -> float | None:
        if self.metrics and self.metrics.get("site_capacity_mw") is not None:
            return float(self.metrics["site_capacity_mw"])
        if self.specification and self.specification.get("site_capacity_mw") is not None:
            return float(self.specification["site_capacity_mw"])
        return None


def list_runs(runs_dir: Path | str | None = None) -> list[str]:
    """Return sorted run folder names under runs/."""
    root = Path(runs_dir) if runs_dir is not None else repo_root() / "runs"
    if not root.is_dir():
        return []
    return sorted(
        path.name
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )


def default_run_id(runs_dir: Path | str | None = None) -> str | None:
    """Prefer demo-100mw when present, else the first listed run."""
    runs = list_runs(runs_dir)
    if not runs:
        return None
    if "demo-100mw" in runs:
        return "demo-100mw"
    return runs[0]


def load_run(
    run_id: str,
    *,
    runs_dir: Path | str | None = None,
) -> RunBundle:
    """Load final/ artifacts for a run; missing pieces are recorded, not raised."""
    root = Path(runs_dir) if runs_dir is not None else repo_root() / "runs"
    run_dir = root / run_id
    bundle = RunBundle(run_id=run_id, run_dir=run_dir)
    if not run_dir.is_dir():
        bundle.notes.append(f"run directory not found: {run_dir}")
        return bundle

    final_dir = run_dir / "final"
    if not final_dir.is_dir():
        bundle.notes.append("final/ package missing — nothing packaged yet")
        bundle.notes.append(_list_run_children(run_dir))
        return bundle

    bundle.final_dir = final_dir
    bundle.profile = _read_csv(final_dir / "load_profile.csv", bundle.missing)
    bundle.detailed = _read_csv(final_dir / "load_profile_detailed.csv", bundle.missing)
    bundle.metrics = _read_json(final_dir / "metrics.json", bundle.missing)
    bundle.specification = _read_json(final_dir / "specification.json", bundle.missing)
    bundle.optimization_summary = _read_json(
        final_dir / "optimization_summary.json", bundle.missing
    )
    bundle.measured_library = _read_json(
        final_dir / "measured_library.json", bundle.missing
    )
    return bundle


def summary_table(
    metrics: dict[str, Any] | None,
    spec: dict[str, Any] | None,
) -> pd.DataFrame:
    """One-row-ish key/value table for notebook display."""
    rows: list[tuple[str, Any]] = []
    if spec:
        for key in (
            "site_capacity_mw",
            "workload_type",
            "number_of_nodes",
            "gpus_per_node",
            "pue",
            "duration_hours",
            "timestep_seconds",
        ):
            if key in spec and spec[key] is not None:
                rows.append((f"spec.{key}", spec[key]))
    if metrics:
        for key in (
            "candidate_id",
            "electrical_validation_status",
            "peak_total_power_mw",
            "average_total_power_mw",
            "peak_it_power_mw",
            "average_it_power_mw",
            "peak_cooling_power_mw",
            "average_cooling_power_mw",
            "peak_auxiliary_power_mw",
            "average_auxiliary_power_mw",
            "peak_capacity_utilization_percent",
            "capacity_headroom_mw",
            "total_energy_mwh",
        ):
            if key in metrics and metrics[key] is not None:
                rows.append((key, metrics[key]))
    if not rows:
        return pd.DataFrame(columns=["field", "value"])
    return pd.DataFrame(rows, columns=["field", "value"])


def plot_power_stack(ax, profile_df: pd.DataFrame, site_capacity_mw: float | None = None):
    """Plot primary power columns vs time; optional site capacity reference."""
    if "time_seconds" not in profile_df.columns:
        raise ValueError("load_profile.csv missing time_seconds")
    t = profile_df["time_seconds"]
    for col in PRIMARY_POWER_COLS:
        if col in profile_df.columns:
            ax.plot(t, profile_df[col], label=col.replace("_", " "))
    if site_capacity_mw is not None:
        ax.axhline(
            site_capacity_mw,
            color="black",
            linestyle="--",
            linewidth=1.0,
            label=f"site capacity ({site_capacity_mw:g} MW)",
        )
    ax.set_xlabel("time (s)")
    ax.set_ylabel("power (MW)")
    ax.set_title("Facility power vs time")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_gpu_utilization(ax, detailed_df: pd.DataFrame):
    """Plot gpu_utilization vs time when present."""
    if "time_seconds" not in detailed_df.columns:
        raise ValueError("detailed profile missing time_seconds")
    if "gpu_utilization" not in detailed_df.columns:
        raise ValueError("detailed profile missing gpu_utilization")
    ax.plot(
        detailed_df["time_seconds"],
        detailed_df["gpu_utilization"],
        color="tab:purple",
        label="gpu_utilization",
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("utilization")
    ax.set_title("GPU utilization vs time")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_candidate_scoreboard(ax, optimization_summary: dict[str, Any]):
    """Bar chart of electrical scores for evaluated candidates; hatch ineligible."""
    records = list(optimization_summary.get("comparison_records") or [])
    if not records:
        ax.text(0.5, 0.5, "no comparison_records", ha="center", va="center")
        ax.set_axis_off()
        return ax

    labels = [str(r.get("candidate_id", "?")) for r in records]
    scores = [
        float(r["electrical_score"]) if r.get("electrical_score") is not None else 0.0
        for r in records
    ]
    eligible = [bool(r.get("eligible")) for r in records]
    colors = ["tab:green" if ok else "tab:gray" for ok in eligible]
    bars = ax.bar(range(len(labels)), scores, color=colors)
    for bar, ok in zip(bars, eligible, strict=True):
        if not ok:
            bar.set_hatch("//")
            bar.set_alpha(0.7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("electrical score")
    ax.set_ylim(0, 110)
    selected = optimization_summary.get("selected_candidate_id")
    title = "Candidate electrical scores (green = eligible)"
    if selected:
        title += f"\nselected={selected}"
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    return ax


def plot_measured_peers(ax, measured_library: dict[str, Any]):
    """Horizontal bar chart of peer realism distances (lower is closer)."""
    peers = list(measured_library.get("peers") or [])
    if not peers:
        ax.text(0.5, 0.5, "no measured peers", ha="center", va="center")
        ax.set_axis_off()
        return ax

    peers_sorted = sorted(
        peers,
        key=lambda p: (
            float("inf")
            if p.get("realism_distance") is None
            else float(p["realism_distance"])
        ),
    )
    labels = [str(p.get("dataset_id", "?")) for p in peers_sorted]
    distances = [
        float(p["realism_distance"]) if p.get("realism_distance") is not None else float("nan")
        for p in peers_sorted
    ]
    best = measured_library.get("best_peer_id")
    colors = [
        "tab:blue" if label == best else "tab:gray" for label in labels
    ]
    ax.barh(range(len(labels)), distances, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("realism distance (lower = closer)")
    ax.set_title(
        f"Measured library peers"
        + (f" (best={best})" if best else "")
    )
    ax.grid(True, axis="x", alpha=0.3)
    return ax


def format_run_header(bundle: RunBundle) -> str:
    """Short text header for the notebook."""
    lines = [f"run_id: {bundle.run_id}", f"path: {bundle.run_dir}"]
    if bundle.notes:
        lines.extend(f"note: {n}" for n in bundle.notes)
    if bundle.missing:
        lines.append("missing: " + ", ".join(bundle.missing))
    summary = bundle.optimization_summary or {}
    if summary:
        lines.append(f"selection_status: {summary.get('selection_status')}")
        lines.append(f"selected_candidate_id: {summary.get('selected_candidate_id')}")
        lines.append(f"stop_reason: {summary.get('stop_reason')}")
        lines.append(f"valid_candidate_ids: {summary.get('valid_candidate_ids')}")
    if bundle.site_capacity_mw is not None:
        lines.append(f"site_capacity_mw: {bundle.site_capacity_mw}")
    wt = None if not bundle.specification else bundle.specification.get("workload_type")
    if wt is not None:
        lines.append(f"workload_type: {wt}")
    return "\n".join(lines)


def _read_csv(path: Path, missing: list[str]) -> pd.DataFrame | None:
    if not path.is_file():
        missing.append(path.name)
        return None
    return pd.read_csv(path)


def _read_json(path: Path, missing: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        missing.append(path.name)
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        missing.append(f"{path.name} (not an object)")
        return None
    return data


def _list_run_children(run_dir: Path) -> str:
    children = sorted(p.name for p in run_dir.iterdir())
    if not children:
        return "run directory is empty"
    return "present under run/: " + ", ".join(children)
