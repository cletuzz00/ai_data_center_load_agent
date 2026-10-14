"""Resample canonical profiles onto a target timestep for fair scoring."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd

from engine.measured.loader import CANONICAL_POWER_COLUMNS, observed_timestep_seconds

# Relative tolerance: treat timesteps as already matched.
_TIMESTEP_MATCH_REL = 0.05
_EPS = 1e-12

AlignAction = Literal["none", "downsample_mean", "skipped_coarser"]


def resample_to_timestep(
    frame: pd.DataFrame,
    target_seconds: float,
    *,
    how: Literal["mean"] = "mean",
) -> pd.DataFrame:
    """Aggregate a finer canonical profile onto ``target_seconds`` bins.

    Power columns are mean-aggregated. If both ``total_power_mw`` and
    ``it_power_mw`` exist, ``pue_observed`` is recomputed per bin as
    total/it (not a mean of ratios). Otherwise ``pue_observed`` is averaged
    when present.
    """
    if how != "mean":
        raise ValueError(f"unsupported resample how={how!r}")
    if target_seconds <= 0:
        raise ValueError(f"target_seconds must be positive, got {target_seconds}")
    if "time_seconds" not in frame.columns or "total_power_mw" not in frame.columns:
        raise ValueError("frame requires time_seconds and total_power_mw")
    if frame.empty:
        raise ValueError("empty profile")

    sorted_frame = frame.sort_values("time_seconds").reset_index(drop=True)
    time_s = np.asarray(sorted_frame["time_seconds"], dtype=float)
    if not np.all(np.isfinite(time_s)):
        raise ValueError("non-finite time_seconds")
    origin = float(time_s[0])
    bin_index = np.floor((time_s - origin) / target_seconds).astype(np.int64)

    work = sorted_frame.copy()
    work["_bin"] = bin_index

    agg_cols = [
        c
        for c in (*CANONICAL_POWER_COLUMNS, "pue_observed")
        if c in work.columns and c != "pue_observed"
    ]
    grouped = work.groupby("_bin", sort=True)
    out = grouped[agg_cols].mean() if agg_cols else pd.DataFrame(index=grouped.size().index)
    out["time_seconds"] = origin + out.index.to_numpy(dtype=float) * target_seconds

    if "total_power_mw" in out.columns and "it_power_mw" in out.columns:
        it = out["it_power_mw"].to_numpy(dtype=float)
        total = out["total_power_mw"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            pue = np.where(np.abs(it) > _EPS, total / it, np.nan)
        out["pue_observed"] = pue
    elif "pue_observed" in work.columns:
        out["pue_observed"] = grouped["pue_observed"].mean()

    out = out.reset_index(drop=True)
    # Stable column order: time first, then known power cols, then pue.
    ordered = ["time_seconds"]
    for column in CANONICAL_POWER_COLUMNS:
        if column in out.columns:
            ordered.append(column)
    if "pue_observed" in out.columns:
        ordered.append("pue_observed")
    extras = [c for c in out.columns if c not in ordered]
    return out[ordered + extras]


def align_candidate_for_scoring(
    candidate: pd.DataFrame,
    target_timestep_seconds: float,
    *,
    match_rel: float = _TIMESTEP_MATCH_REL,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Align candidate sampling to the reference timestep used for scoring.

    - Finer candidate → mean-downsample to ``target_timestep_seconds``.
    - Matched (within ``match_rel``) → no change.
    - Coarser candidate → no upsample; return as-is with a note.
    """
    if target_timestep_seconds <= 0:
        raise ValueError(
            f"target_timestep_seconds must be positive, got {target_timestep_seconds}"
        )

    native = observed_timestep_seconds(candidate)
    meta: dict[str, Any] = {
        "candidate_timestep_native": native,
        "score_timestep_seconds": float(target_timestep_seconds),
        "resampled": False,
        "align_action": "none",
        "n_samples_native": int(len(candidate)),
        "n_samples_scored": int(len(candidate)),
        "notes": [],
    }

    if native is None:
        meta["align_action"] = "none"
        meta["notes"].append("candidate timestep unknown; scoring native series")
        return candidate.copy(), meta

    rel = abs(native - target_timestep_seconds) / max(target_timestep_seconds, _EPS)
    if rel <= match_rel:
        meta["align_action"] = "none"
        meta["notes"].append("candidate timestep already matches score timestep")
        return candidate.copy(), meta

    if native < target_timestep_seconds:
        aligned = resample_to_timestep(candidate, target_timestep_seconds)
        meta["resampled"] = True
        meta["align_action"] = "downsample_mean"
        meta["n_samples_scored"] = int(len(aligned))
        meta["notes"].append(
            f"downsampled candidate from {native:g}s to {target_timestep_seconds:g}s "
            f"({meta['n_samples_native']} → {meta['n_samples_scored']} samples)"
        )
        return aligned, meta

    meta["align_action"] = "skipped_coarser"
    meta["notes"].append(
        f"candidate timestep {native:g}s is coarser than score timestep "
        f"{target_timestep_seconds:g}s; scoring native series without upsampling"
    )
    return candidate.copy(), meta


def resolve_score_timestep(
    reference_frame: pd.DataFrame,
    *,
    manifest_timestep_seconds: float | None = None,
) -> float:
    """Prefer observed reference median Δt; fall back to manifest timestep."""
    observed = observed_timestep_seconds(reference_frame)
    if observed is not None and observed > 0:
        return float(observed)
    if manifest_timestep_seconds is not None and manifest_timestep_seconds > 0:
        return float(manifest_timestep_seconds)
    raise ValueError("cannot resolve score timestep from reference or manifest")
