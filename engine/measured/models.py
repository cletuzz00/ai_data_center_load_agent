"""Models for measured datasets, profile features, and realism scores."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FEATURE_VERSION = "measured_features_v1"

DatasetRole = Literal["train", "holdout", "prior", "full"]
DatasetFormat = Literal["frontier_v1", "canonical_v1"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MeasuredSplitConfig(_StrictModel):
    strategy: Literal["chronological"] = "chronological"
    train_end_exclusive: str
    train_role: DatasetRole = "train"
    holdout_role: DatasetRole = "holdout"


class MeasuredDatasetManifest(_StrictModel):
    dataset_id: str
    source_csv: str
    source_sha256: str | None = None
    format: DatasetFormat = "frontier_v1"
    timestep_seconds: float = 600.0
    timezone_note: str | None = None
    units: dict[str, str] = Field(default_factory=dict)
    column_map: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    split: MeasuredSplitConfig
    feature_version: str = FEATURE_VERSION


class ProfileFeatures(_StrictModel):
    feature_version: str = FEATURE_VERSION
    n_samples: int
    duration_seconds: float
    timestep_seconds: float | None = None
    mean_total_mw: float
    std_total_mw: float
    min_total_mw: float
    max_total_mw: float
    load_factor: float
    p10_total_mw: float
    p50_total_mw: float
    p90_total_mw: float
    p99_total_mw: float
    peak_ramp_mw_per_min: float | None = None
    mean_abs_ramp_mw_per_min: float | None = None
    p95_abs_ramp_mw_per_min: float | None = None
    lag1_autocorr: float | None = None
    normalized_power_histogram: list[float] = Field(default_factory=list)
    histogram_bin_edges: list[float] = Field(default_factory=list)
    mean_it_mw: float | None = None
    peak_it_mw: float | None = None
    pue_proxy: float | None = None
    mean_cooling_mw: float | None = None
    cooling_share_of_overhead: float | None = None
    mean_auxiliary_mw: float | None = None
    mean_pue_observed: float | None = None
    extras: dict[str, float] = Field(default_factory=dict)


class RealismComponent(_StrictModel):
    name: str
    weight: float
    relative_error: float | None = None
    included: bool = True


class RealismScore(_StrictModel):
    feature_version: str = FEATURE_VERSION
    realism_distance: float
    components: list[RealismComponent] = Field(default_factory=list)
    reference_role: DatasetRole | str = "holdout"
    candidate_label: str | None = None
    notes: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
