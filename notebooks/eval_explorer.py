"""Held-out LAST eval helpers: readiness gating, scoring, and overlay plots."""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml

from engine.measured.loader import load_manifest, load_measured_profile, resolve_dataset_path
from engine.measured.models import MeasuredValidationResult
from engine.measured.validator import MeasuredRealismValidator
from notebooks.run_explorer import RunBundle, load_run
from shared.paths import repo_root

Status = Literal["ready", "skip", "pending", "scored"]

# Dense Requirements-style briefs (fleet → watts → PUE → scheduling).
_MSG_PERLMUTTER = (
    "Generate a 24-hour electrical load profile for a 6.9 MW NERSC Perlmutter-class "
    "HPC AI/training facility. Fleet: 1,792 GPU nodes, 4 GPUs per node (NVIDIA A100). "
    "Each GPU draws 100 W idle and 400 W at max. CPU 280 W, memory 150 W, other node "
    "power 80 W per node. PSU efficiency 0.94, PUE 1.1, power factor 0.95, cooling "
    "fraction of overhead 0.85. Workload type: mixed. Timestep 60 seconds. Random seed 42. "
    "Workload type: mixed. "
    "Scheduling: about 55% of GPUs run long training/HPC jobs at ~0.85 utilization, "
    "mean duration about 4 hours, arriving steadily. About 25% run shorter batch jobs "
    "at ~0.7 utilization, mean duration about 45 minutes, poisson arrivals. "
    "Idle floor utilization 0.15."
)
_MSG_CORI = (
    "Generate a 24-hour electrical load profile for a 5.7 MW NERSC Cori-class HPC "
    "facility. Fleet: 9,688 nodes, 1 GPU-equivalent accelerator per node (model each "
    "KNL node as one accelerator socket). Each accelerator draws 80 W idle and 215 W "
    "at max. CPU 120 W, memory 60 W, other node power 40 W per node. PSU efficiency "
    "0.92, PUE 1.2, power factor 0.95, cooling fraction of overhead 0.85. Workload "
    "type: mixed. Timestep 30 seconds. Random seed 42. "
    "Workload type: mixed. "
    "Scheduling: about 70% of accelerators run long HPC jobs at ~0.8 utilization, "
    "mean duration about 3 hours, arriving steadily. About 15% run shorter batch jobs "
    "at ~0.6 utilization, mean duration about 30 minutes, poisson arrivals. "
    "Idle floor utilization 0.2."
)
_MSG_LUMI = (
    "Generate a 24-hour electrical load profile for a 7.973 MW CSC LUMI-G-class "
    "AI/HPC facility. Fleet: 2,560 GPU nodes, 4 GPUs per node (AMD Instinct MI250X). "
    "Each GPU draws 150 W idle and 560 W at max. CPU 280 W, memory 200 W, other node "
    "power 100 W per node. PSU efficiency 0.94, PUE 1.1, power factor 0.95, cooling "
    "fraction of overhead 0.85. Workload type: mixed. Timestep 600 seconds. Random "
    "seed 42. "
    "Workload type: mixed. "
    "Scheduling: about 65% of GPUs run long training jobs at ~0.9 utilization, mean "
    "duration about 6 hours, arriving steadily. About 20% run medium HPC jobs at "
    "~0.75 utilization, mean duration about 90 minutes, poisson arrivals. "
    "Idle floor utilization 0.12."
)
_MSG_HAWK = (
    "Generate a 24-hour electrical load profile for a 3.45 MW HLRS Hawk-class HPC "
    "facility (nameplate TDP about 4.49 MW; site is hardware-overprovisioned so stay "
    "under 3.45 MW provisioned). Fleet: 5,632 nodes, 1 GPU-equivalent accelerator "
    "per node for the AI/expansion partition model. Each accelerator draws 100 W idle "
    "and 400 W at max. CPU 250 W, memory 100 W, other node power 50 W per node. PSU "
    "efficiency 0.93, PUE 1.25, power factor 0.95, cooling fraction of overhead 0.85. "
    "Workload type: mixed. Timestep 900 seconds. Random seed 42. "
    "Workload type: mixed. "
    "Scheduling: about 75% of accelerators run long HPC jobs at ~0.85 utilization, "
    "mean duration about 4 hours, arriving steadily. About 10% run shorter jobs at "
    "~0.65 utilization, mean duration about 40 minutes, poisson arrivals. "
    "Idle floor utilization 0.18."
)


@dataclass(frozen=True)
class LastTarget:
    """One LAST held-out facility eval target."""

    dataset_id: str
    name: str
    run_id: str
    csv_rel: str
    manifest_rel: str
    reference_rel: str
    site_capacity_mw: float
    target_mw: float
    message: str


@dataclass
class TargetReadiness:
    target: LastTarget
    status: Status
    reason: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class EvalScore:
    target: LastTarget
    status: Status
    reason: str = ""
    bundle: RunBundle | None = None
    validation: MeasuredValidationResult | None = None
    holdout: pd.DataFrame | None = None


LAST_TARGETS: tuple[LastTarget, ...] = (
    LastTarget(
        dataset_id="last_perlmutter_2023",
        name="perlmutter",
        run_id="eval-perlmutter",
        csv_rel="datasets/llnl_last/Perlmutter_power_60_sec.csv",
        manifest_rel="datasets/llnl_last/perlmutter/manifest.yaml",
        reference_rel="datasets/llnl_last/perlmutter/reference_spec.yaml",
        site_capacity_mw=6.9,
        target_mw=2.583,
        message=_MSG_PERLMUTTER,
    ),
    LastTarget(
        dataset_id="last_cori_2022_2023",
        name="cori",
        run_id="eval-cori",
        csv_rel="datasets/llnl_last/Cori_power_30_sec.csv",
        manifest_rel="datasets/llnl_last/cori/manifest.yaml",
        reference_rel="datasets/llnl_last/cori/reference_spec.yaml",
        site_capacity_mw=5.7,
        target_mw=3.388,
        message=_MSG_CORI,
    ),
    LastTarget(
        dataset_id="last_lumi_2023_2024",
        name="lumi",
        run_id="eval-lumi",
        csv_rel="datasets/llnl_last/Lumi_power_10_min.csv",
        manifest_rel="datasets/llnl_last/lumi/manifest.yaml",
        reference_rel="datasets/llnl_last/lumi/reference_spec.yaml",
        site_capacity_mw=7.973,
        target_mw=4.036,
        message=_MSG_LUMI,
    ),
    LastTarget(
        dataset_id="last_hawk_2023",
        name="hawk",
        run_id="eval-hawk",
        csv_rel="datasets/llnl_last/Hawk_power_15_min.csv",
        manifest_rel="datasets/llnl_last/hawk/manifest.yaml",
        reference_rel="datasets/llnl_last/hawk/reference_spec.yaml",
        site_capacity_mw=3.45,
        target_mw=2.799,
        message=_MSG_HAWK,
    ),
)

_REQUIRED_REFERENCE_KEYS = (
    "dataset_id",
    "project_name",
    "site_capacity_mw",
    "provenance",
)


def pipeline_command(target: LastTarget) -> str:
    """Exact CLI for one held-out LAST eval run."""
    return (
        "PYTHONPATH=. python -m pipeline \\\n"
        f"  --run-id {target.run_id} \\\n"
        f"  --message {shlex.quote(target.message)} \\\n"
        f"  --target-mw {target.target_mw} \\\n"
        f"  --measured-dataset {target.csv_rel} \\\n"
        f"  --measured-manifest {target.manifest_rel} \\\n"
        "  --no-measured-library"
    )


def target_readiness(
    target: LastTarget,
    *,
    root: Path | str | None = None,
) -> TargetReadiness:
    """Skip when CSV, manifest, or reference_spec is missing/invalid."""
    base = Path(root) if root is not None else repo_root()
    csv_path = base / target.csv_rel
    manifest_path = base / target.manifest_rel
    reference_path = base / target.reference_rel

    if not csv_path.is_file():
        return TargetReadiness(target, "skip", f"CSV missing: {target.csv_rel}")
    if not manifest_path.is_file():
        return TargetReadiness(target, "skip", f"manifest missing: {target.manifest_rel}")
    if not reference_path.is_file():
        return TargetReadiness(
            target, "skip", f"reference_spec missing: {target.reference_rel}"
        )

    try:
        raw = yaml.safe_load(reference_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 — surface parse errors as skip
        return TargetReadiness(target, "skip", f"reference_spec unreadable: {exc}")
    if not isinstance(raw, dict):
        return TargetReadiness(target, "skip", "reference_spec is not a mapping")
    missing_keys: list[str] = []
    for key in _REQUIRED_REFERENCE_KEYS:
        value = raw.get(key)
        if value is None:
            missing_keys.append(key)
            continue
        if key == "provenance" and (not isinstance(value, dict) or not value):
            missing_keys.append(key)
    if missing_keys:
        return TargetReadiness(
            target,
            "skip",
            "reference_spec incomplete: " + ", ".join(missing_keys),
        )

    try:
        manifest = load_manifest(manifest_path)
        if manifest.dataset_id != target.dataset_id:
            return TargetReadiness(
                target,
                "skip",
                f"manifest dataset_id mismatch: {manifest.dataset_id} != {target.dataset_id}",
            )
        if manifest.format != "last_power_v1":
            return TargetReadiness(
                target,
                "skip",
                f"unexpected format: {manifest.format}",
            )
        resolve_dataset_path(csv_path, base=base)
        frame = load_measured_profile(csv_path, manifest=manifest)
    except Exception as exc:  # noqa: BLE001
        return TargetReadiness(target, "skip", f"loader/manifest failure: {exc}")

    if frame.empty or "total_power_mw" not in frame.columns:
        return TargetReadiness(target, "skip", "loaded frame empty or missing total_power_mw")

    notes: list[str] = []
    train_derived = raw.get("train_derived")
    if not isinstance(train_derived, dict) or not train_derived.get("mean_total_mw"):
        notes.append("train_derived incomplete (run derive-spec)")

    return TargetReadiness(target, "ready", notes=notes)


def score_run_against_measured(
    target: LastTarget,
    *,
    run_id: str | None = None,
    runs_dir: Path | str | None = None,
    root: Path | str | None = None,
) -> EvalScore:
    """Score runs/<run_id>/final against LAST holdout; pending/skip otherwise."""
    ready = target_readiness(target, root=root)
    if ready.status == "skip":
        return EvalScore(target, "skip", ready.reason)

    rid = run_id or target.run_id
    bundle = load_run(rid, runs_dir=runs_dir)
    if not bundle.has_final or bundle.profile is None:
        return EvalScore(
            target,
            "pending",
            "final/ package or load_profile.csv missing — run the pipeline command first",
            bundle=bundle,
        )

    base = Path(root) if root is not None else repo_root()
    try:
        validator = MeasuredRealismValidator(
            base / target.csv_rel,
            base / target.manifest_rel,
        )
        validation = validator.validate(
            bundle.profile,
            candidate_label=rid,
        )
    except Exception as exc:  # noqa: BLE001
        return EvalScore(
            target,
            "skip",
            f"measured validation failed: {exc}",
            bundle=bundle,
        )

    return EvalScore(
        target,
        "scored",
        bundle=bundle,
        validation=validation,
        holdout=validator.holdout,
    )


def readiness_table(
    results: list[TargetReadiness] | None = None,
    *,
    root: Path | str | None = None,
) -> pd.DataFrame:
    """One row per LAST target with readiness + command."""
    rows = results if results is not None else [target_readiness(t, root=root) for t in LAST_TARGETS]
    records = []
    for item in rows:
        t = item.target
        records.append(
            {
                "name": t.name,
                "dataset_id": t.dataset_id,
                "run_id": t.run_id,
                "status": item.status,
                "reason": item.reason or ("; ".join(item.notes) if item.notes else ""),
                "target_mw": t.target_mw,
                "site_capacity_mw": t.site_capacity_mw,
            }
        )
    return pd.DataFrame(records)


def score_summary_table(scores: list[EvalScore]) -> pd.DataFrame:
    """Compact metrics table across scored/pending/skipped targets."""
    records = []
    for item in scores:
        v = item.validation
        series = None if v is None else v.series
        distance = None
        if v is not None and v.realism_score is not None:
            distance = v.realism_score.realism_distance
        records.append(
            {
                "name": item.target.name,
                "run_id": item.target.run_id,
                "status": item.status,
                "passed": None if v is None else v.passed,
                "realism_distance": distance,
                "normalized_rmse": None if series is None else series.normalized_rmse,
                "pearson_correlation": None if series is None else series.pearson_correlation,
                "n_samples": None if series is None else series.n_samples,
                "reason": item.reason,
            }
        )
    return pd.DataFrame(records)


def plot_eval_overlay(
    ax,
    score: EvalScore,
    *,
    max_points: int = 2000,
):
    """Overlay generated total power vs holdout total (time-rebased)."""
    if score.status != "scored" or score.bundle is None or score.bundle.profile is None:
        ax.text(0.5, 0.5, f"{score.target.name}: {score.status}", ha="center", va="center")
        ax.set_axis_off()
        return ax
    if score.holdout is None or score.holdout.empty:
        ax.text(0.5, 0.5, f"{score.target.name}: no holdout", ha="center", va="center")
        ax.set_axis_off()
        return ax

    profile = score.bundle.profile
    holdout = score.holdout
    gen_t = profile["time_seconds"].to_numpy(dtype=float)
    gen_p = profile["total_power_mw"].to_numpy(dtype=float)
    ref_t = holdout["time_seconds"].to_numpy(dtype=float)
    ref_p = holdout["total_power_mw"].to_numpy(dtype=float)

    def _thin(t, p):
        if len(t) <= max_points:
            return t, p
        step = max(1, len(t) // max_points)
        return t[::step], p[::step]

    ref_t, ref_p = _thin(ref_t, ref_p)
    gen_t, gen_p = _thin(gen_t, gen_p)
    ax.plot(ref_t, ref_p, label="holdout total", alpha=0.7, linewidth=1.0)
    ax.plot(gen_t, gen_p, label="generated total", alpha=0.9, linewidth=1.2)
    ax.axhline(
        score.target.site_capacity_mw,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=f"capacity {score.target.site_capacity_mw:g} MW",
    )
    ax.set_xlabel("time (s, rebased)")
    ax.set_ylabel("power (MW)")
    title = f"{score.target.name} ({score.target.run_id})"
    if score.validation is not None and score.validation.realism_score is not None:
        title += f"  dist={score.validation.realism_score.realism_distance:.3f}"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax
