"""Deterministic profile feature extraction (measured_features_v1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engine.measured.loader import observed_timestep_seconds
from engine.measured.models import FEATURE_VERSION, ProfileFeatures

HISTOGRAM_BINS = 10
_EPS = 1e-12


def extract_features(frame: pd.DataFrame) -> ProfileFeatures:
    """Extract statistical features from a canonical measured/generated profile."""
    if "time_seconds" not in frame.columns or "total_power_mw" not in frame.columns:
        raise ValueError("frame requires time_seconds and total_power_mw")

    time_s = np.asarray(frame["time_seconds"], dtype=float)
    total = np.asarray(frame["total_power_mw"], dtype=float)
    if total.size == 0:
        raise ValueError("empty profile")
    if not np.all(np.isfinite(total)) or not np.all(np.isfinite(time_s)):
        raise ValueError("non-finite values in time_seconds/total_power_mw")

    mean = float(np.mean(total))
    peak = float(np.max(total))
    load_factor = float(mean / peak) if peak > _EPS else 0.0
    percentiles = np.percentile(total, [10, 50, 90, 99])
    ramp_peak, ramp_mean, ramp_p95 = _ramp_stats(total, time_s)
    hist, edges = _normalized_histogram(total, peak)
    timestep = observed_timestep_seconds(frame)
    duration = float(time_s[-1] - time_s[0]) if time_s.size else 0.0

    mean_it = peak_it = pue_proxy = None
    if "it_power_mw" in frame.columns:
        it = np.asarray(frame["it_power_mw"], dtype=float)
        if np.all(np.isfinite(it)):
            mean_it = float(np.mean(it))
            peak_it = float(np.max(it))
            if mean_it > _EPS:
                pue_proxy = float(mean / mean_it)

    mean_cooling = cooling_share = None
    if "cooling_power_mw" in frame.columns:
        cooling = np.asarray(frame["cooling_power_mw"], dtype=float)
        if np.all(np.isfinite(cooling)):
            mean_cooling = float(np.mean(cooling))
            overhead = total - (
                np.asarray(frame["it_power_mw"], dtype=float)
                if "it_power_mw" in frame.columns
                else np.zeros_like(total)
            )
            positive_overhead = overhead[overhead > _EPS]
            if positive_overhead.size and "it_power_mw" in frame.columns:
                cool_on_oh = cooling[overhead > _EPS] / positive_overhead
                cooling_share = float(np.mean(cool_on_oh[np.isfinite(cool_on_oh)]))

    mean_aux = None
    if "auxiliary_power_mw" in frame.columns:
        aux = np.asarray(frame["auxiliary_power_mw"], dtype=float)
        if np.all(np.isfinite(aux)):
            mean_aux = float(np.mean(aux))

    mean_pue_obs = None
    if "pue_observed" in frame.columns:
        pue = np.asarray(frame["pue_observed"], dtype=float)
        finite = pue[np.isfinite(pue)]
        if finite.size:
            mean_pue_obs = float(np.mean(finite))

    return ProfileFeatures(
        feature_version=FEATURE_VERSION,
        n_samples=int(total.size),
        duration_seconds=duration,
        timestep_seconds=timestep,
        mean_total_mw=mean,
        std_total_mw=float(np.std(total)),
        min_total_mw=float(np.min(total)),
        max_total_mw=peak,
        load_factor=load_factor,
        p10_total_mw=float(percentiles[0]),
        p50_total_mw=float(percentiles[1]),
        p90_total_mw=float(percentiles[2]),
        p99_total_mw=float(percentiles[3]),
        peak_ramp_mw_per_min=ramp_peak,
        mean_abs_ramp_mw_per_min=ramp_mean,
        p95_abs_ramp_mw_per_min=ramp_p95,
        lag1_autocorr=_lag1_autocorr(total),
        normalized_power_histogram=hist,
        histogram_bin_edges=edges,
        mean_it_mw=mean_it,
        peak_it_mw=peak_it,
        pue_proxy=pue_proxy,
        mean_cooling_mw=mean_cooling,
        cooling_share_of_overhead=cooling_share,
        mean_auxiliary_mw=mean_aux,
        mean_pue_observed=mean_pue_obs,
    )


def _ramp_stats(
    total: np.ndarray, time_s: np.ndarray
) -> tuple[float | None, float | None, float | None]:
    if total.size < 2:
        return None, None, None
    deltas_p = np.diff(total)
    deltas_t = np.diff(time_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = np.abs(deltas_p / (deltas_t / 60.0))
    finite = ramp[np.isfinite(ramp)]
    if finite.size == 0:
        return None, None, None
    return (
        float(np.max(finite)),
        float(np.mean(finite)),
        float(np.percentile(finite, 95)),
    )


def _lag1_autocorr(total: np.ndarray) -> float | None:
    if total.size < 3:
        return None
    x0 = total[:-1]
    x1 = total[1:]
    if np.std(x0) < _EPS or np.std(x1) < _EPS:
        return None
    corr = np.corrcoef(x0, x1)[0, 1]
    if not np.isfinite(corr):
        return None
    return float(corr)


def _normalized_histogram(total: np.ndarray, peak: float) -> tuple[list[float], list[float]]:
    edges = np.linspace(0.0, 1.0, HISTOGRAM_BINS + 1)
    if peak <= _EPS:
        counts = np.zeros(HISTOGRAM_BINS, dtype=float)
        counts[0] = 1.0
        return counts.tolist(), edges.tolist()
    normalized = np.clip(total / peak, 0.0, 1.0)
    counts, _ = np.histogram(normalized, bins=edges)
    total_count = float(counts.sum())
    if total_count <= 0:
        probs = np.zeros(HISTOGRAM_BINS, dtype=float)
    else:
        probs = counts.astype(float) / total_count
    return probs.tolist(), edges.tolist()
