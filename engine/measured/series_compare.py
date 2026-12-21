"""Compare candidate vs measured holdout windows on real power series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.measured.models import SeriesCompareMetrics

_EPS = 1e-12


def select_holdout_window(
    holdout: pd.DataFrame,
    *,
    duration_seconds: float,
    timestep_seconds: float,
    seed: int = 0,
) -> tuple[pd.DataFrame, float, float]:
    """Pick a contiguous holdout window matching candidate duration.

    Returns (window_frame, start_seconds, end_seconds) on the holdout time axis.
    """
    if holdout.empty:
        raise ValueError("empty holdout")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    frame = holdout.sort_values("time_seconds").reset_index(drop=True)
    time_s = np.asarray(frame["time_seconds"], dtype=float)
    n_needed = max(2, int(round(duration_seconds / max(timestep_seconds, _EPS))) + 1)
    if len(frame) <= n_needed:
        start = float(time_s[0])
        end = float(time_s[-1])
        return frame.copy(), start, end

    max_start = len(frame) - n_needed
    rng = np.random.default_rng(seed)
    start_idx = int(rng.integers(0, max_start + 1))
    window = frame.iloc[start_idx : start_idx + n_needed].reset_index(drop=True)
    # Rebase window time to 0 for fair alignment with candidate.
    origin = float(window["time_seconds"].iloc[0])
    window = window.copy()
    window["time_seconds"] = window["time_seconds"].astype(float) - origin
    start = float(time_s[start_idx])
    end = float(time_s[start_idx + n_needed - 1])
    return window, start, end


def compare_normalized_series(
    candidate: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    max_excerpt_points: int = 50,
) -> SeriesCompareMetrics:
    """Peak-normalize total_power_mw and compute RMSE + Pearson correlation.

    Series are interpolated onto a common relative time grid when lengths differ.
    """
    if "total_power_mw" not in candidate.columns or "total_power_mw" not in reference.columns:
        raise ValueError("both frames require total_power_mw")

    c_t = np.asarray(candidate["time_seconds"], dtype=float)
    r_t = np.asarray(reference["time_seconds"], dtype=float)
    c_p = np.asarray(candidate["total_power_mw"], dtype=float)
    r_p = np.asarray(reference["total_power_mw"], dtype=float)

    c_peak = float(np.nanmax(c_p)) if c_p.size else 0.0
    r_peak = float(np.nanmax(r_p)) if r_p.size else 0.0
    c_norm = c_p / max(c_peak, _EPS)
    r_norm = r_p / max(r_peak, _EPS)

    # Common grid: use candidate times, interpolate reference.
    if r_t.size >= 2 and c_t.size >= 1:
        r_on_c = np.interp(c_t, r_t, r_norm, left=r_norm[0], right=r_norm[-1])
        grid_c = c_norm
        grid_r = r_on_c
    else:
        n = min(c_norm.size, r_norm.size)
        grid_c = c_norm[:n]
        grid_r = r_norm[:n]

    n = int(grid_c.size)
    rmse = corr = None
    if n >= 2:
        diff = grid_c - grid_r
        rmse = float(np.sqrt(np.mean(np.square(diff))))
        if np.std(grid_c) > _EPS and np.std(grid_r) > _EPS:
            corr = float(np.corrcoef(grid_c, grid_r)[0, 1])
            if not np.isfinite(corr):
                corr = None

    excerpt_n = min(max_excerpt_points, n) if n else 0
    if excerpt_n > 0 and n > excerpt_n:
        idx = np.linspace(0, n - 1, excerpt_n).astype(int)
        excerpt_c = [float(grid_c[i]) for i in idx]
        excerpt_r = [float(grid_r[i]) for i in idx]
    else:
        excerpt_c = [float(x) for x in grid_c]
        excerpt_r = [float(x) for x in grid_r]

    return SeriesCompareMetrics(
        n_samples=n,
        normalized_rmse=rmse,
        pearson_correlation=corr,
        candidate_peak_mw=c_peak if c_p.size else None,
        reference_peak_mw=r_peak if r_p.size else None,
        excerpt_candidate=excerpt_c,
        excerpt_reference=excerpt_r,
    )
