"""Deterministic measured-profile ingest, features, and realism scoring."""

from __future__ import annotations

from engine.measured.distance import realism_distance
from engine.measured.features import extract_features
from engine.measured.loader import load_measured_profile
from engine.measured.models import (
    MeasuredDatasetManifest,
    MeasuredValidationResult,
    ProfileFeatures,
    RealismScore,
)
from engine.measured.prior import (
    build_measured_prior,
    format_prior_summary,
    load_train_features,
    prior_hash,
)
from engine.measured.resample import (
    align_candidate_for_scoring,
    resample_to_timestep,
    resolve_score_timestep,
)
from engine.measured.split import chronological_split
from engine.measured.library import MeasuredLibrary
from engine.measured.validator import MeasuredRealismValidator

__all__ = [
    "MeasuredDatasetManifest",
    "MeasuredLibrary",
    "MeasuredRealismValidator",
    "MeasuredValidationResult",
    "ProfileFeatures",
    "RealismScore",
    "align_candidate_for_scoring",
    "build_measured_prior",
    "chronological_split",
    "extract_features",
    "format_prior_summary",
    "load_measured_profile",
    "load_train_features",
    "prior_hash",
    "realism_distance",
    "resample_to_timestep",
    "resolve_score_timestep",
]
