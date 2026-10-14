"""Chronological train / holdout splits for measured profiles."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from engine.measured.models import MeasuredDatasetManifest


@dataclass(frozen=True)
class ProfileSplit:
    train: pd.DataFrame
    holdout: pd.DataFrame
    train_end_exclusive: pd.Timestamp


def chronological_split(
    frame: pd.DataFrame,
    *,
    manifest: MeasuredDatasetManifest | None = None,
    train_end_exclusive: str | pd.Timestamp | None = None,
) -> ProfileSplit:
    """Split on wall-clock timestamp when present, else on time_seconds quantile.

    Frontier loads include `timestamp`. Canonical generator profiles may only
    have `time_seconds`; in that case `train_end_exclusive` must be a fraction
    string like '0.75' or a Timedelta is not used—pass absolute second cut via
    numeric string.
    """
    cut = train_end_exclusive
    if cut is None:
        if manifest is None:
            raise ValueError("manifest or train_end_exclusive required")
        cut = manifest.split.train_end_exclusive

    if "timestamp" in frame.columns:
        ts = pd.to_datetime(frame["timestamp"], errors="coerce")
        if ts.isna().any():
            raise ValueError("timestamp column has unparseable values")
        boundary = pd.Timestamp(cut)
        train = frame.loc[ts < boundary].copy().reset_index(drop=True)
        holdout = frame.loc[ts >= boundary].copy().reset_index(drop=True)
        if train.empty or holdout.empty:
            raise ValueError(
                f"chronological split produced empty side "
                f"(train={len(train)}, holdout={len(holdout)}, cut={boundary})"
            )
        # Re-base time_seconds within each split for feature extraction consistency.
        train = _rebase_time_seconds(train)
        holdout = _rebase_time_seconds(holdout)
        return ProfileSplit(train=train, holdout=holdout, train_end_exclusive=boundary)

    # Fallback: interpret cut as absolute time_seconds threshold.
    boundary_s = float(cut)
    time_s = pd.to_numeric(frame["time_seconds"], errors="coerce")
    train = frame.loc[time_s < boundary_s].copy().reset_index(drop=True)
    holdout = frame.loc[time_s >= boundary_s].copy().reset_index(drop=True)
    if train.empty or holdout.empty:
        raise ValueError(
            f"time_seconds split produced empty side "
            f"(train={len(train)}, holdout={len(holdout)}, cut={boundary_s})"
        )
    train = _rebase_time_seconds(train)
    holdout = _rebase_time_seconds(holdout)
    return ProfileSplit(
        train=train,
        holdout=holdout,
        train_end_exclusive=pd.Timestamp("1970-01-01") + pd.to_timedelta(boundary_s, unit="s"),
    )


def _rebase_time_seconds(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    origin = float(out["time_seconds"].iloc[0])
    out["time_seconds"] = out["time_seconds"].astype(float) - origin
    return out
