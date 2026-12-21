"""Train-only measured priors for LLM prompts (statistics, never raw series)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from engine.measured.features import extract_features
from engine.measured.loader import load_manifest, load_measured_profile, resolve_dataset_path
from engine.measured.models import MeasuredDatasetManifest, ProfileFeatures
from engine.measured.split import chronological_split


def load_train_features(
    dataset: Path | str,
    manifest: MeasuredDatasetManifest | Path | str,
    *,
    verify_hash: bool = False,
) -> ProfileFeatures:
    """Load dataset, apply chronological split, return train-split features only."""
    manifest_obj = (
        manifest
        if isinstance(manifest, MeasuredDatasetManifest)
        else load_manifest(manifest)
    )
    frame = load_measured_profile(
        resolve_dataset_path(dataset),
        manifest=manifest_obj,
        verify_hash=verify_hash,
    )
    split = chronological_split(frame, manifest=manifest_obj)
    return extract_features(split.train)


def format_prior_summary(
    features: ProfileFeatures,
    *,
    dataset_id: str | None = None,
) -> str:
    """Compact statistics for Programmer/PCoder. No histograms or raw series."""
    intro = [
        "MEASURED WORKLOAD PRIOR (statistics only).",
        "Match these statistics in the generative workload process.",
        "Do not embed, copy, interpolate, or hard-code the measured time series.",
        "Do not invent numeric arrays that reproduce a specific measured day.",
    ]
    stats: list[str] = []
    if dataset_id:
        stats.append(f"dataset_id: {dataset_id}")
    stats.append(f"feature_version: {features.feature_version}")
    stats.append(f"n_samples (train): {features.n_samples}")
    if features.timestep_seconds is not None:
        stats.append(f"timestep_seconds: {features.timestep_seconds:.6g}")
    stats.extend(
        [
            f"total_power_mw mean: {features.mean_total_mw:.6g}",
            f"total_power_mw std: {features.std_total_mw:.6g}",
            f"total_power_mw min: {features.min_total_mw:.6g}",
            f"total_power_mw peak (max): {features.max_total_mw:.6g}",
            f"load_factor (mean/peak): {features.load_factor:.6g}",
            f"total_power_mw p10: {features.p10_total_mw:.6g}",
            f"total_power_mw p50: {features.p50_total_mw:.6g}",
            f"total_power_mw p90: {features.p90_total_mw:.6g}",
            f"total_power_mw p99: {features.p99_total_mw:.6g}",
        ]
    )
    if features.p95_abs_ramp_mw_per_min is not None:
        stats.append(
            f"p95_abs_ramp_mw_per_min: {features.p95_abs_ramp_mw_per_min:.6g}"
        )
    if features.peak_ramp_mw_per_min is not None:
        stats.append(f"peak_ramp_mw_per_min: {features.peak_ramp_mw_per_min:.6g}")
    if features.lag1_autocorr is not None:
        stats.append(f"lag1_autocorr: {features.lag1_autocorr:.6g}")
    if features.pue_proxy is not None:
        stats.append(f"pue_proxy (mean_total/mean_it): {features.pue_proxy:.6g}")
    if features.mean_it_mw is not None:
        stats.append(f"it_power_mw mean: {features.mean_it_mw:.6g}")
    if features.peak_it_mw is not None:
        stats.append(f"it_power_mw peak: {features.peak_it_mw:.6g}")
    if features.mean_cooling_mw is not None:
        stats.append(f"cooling_power_mw mean: {features.mean_cooling_mw:.6g}")
    if features.mean_auxiliary_mw is not None:
        stats.append(f"auxiliary_power_mw mean: {features.mean_auxiliary_mw:.6g}")
    return "\n".join(intro + [f"- {line}" for line in stats])


def prior_hash(prior_text: str) -> str:
    return hashlib.sha256(prior_text.encode("utf-8")).hexdigest()


def build_measured_prior(
    dataset: Path | str,
    manifest: MeasuredDatasetManifest | Path | str,
    *,
    verify_hash: bool = False,
) -> tuple[str, ProfileFeatures, MeasuredDatasetManifest]:
    """Convenience: load train features and format prior text."""
    manifest_obj = (
        manifest
        if isinstance(manifest, MeasuredDatasetManifest)
        else load_manifest(manifest)
    )
    features = load_train_features(
        dataset, manifest_obj, verify_hash=verify_hash
    )
    text = format_prior_summary(features, dataset_id=manifest_obj.dataset_id)
    return text, features, manifest_obj
