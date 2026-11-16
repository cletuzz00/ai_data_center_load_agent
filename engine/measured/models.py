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


class SeriesCompareMetrics(_StrictModel):
    """Real-series comparison after timestep alignment and peak normalization."""

    n_samples: int
    normalized_rmse: float | None = None
    pearson_correlation: float | None = None
    candidate_peak_mw: float | None = None
    reference_peak_mw: float | None = None
    window_start_seconds: float | None = None
    window_end_seconds: float | None = None
    excerpt_candidate: list[float] = Field(default_factory=list)
    excerpt_reference: list[float] = Field(default_factory=list)


class MeasuredValidationConfig(_StrictModel):
    """Thresholds for MeasuredRealismValidator (deterministic)."""

    max_realism_distance: float = 1.5
    min_pearson_correlation: float = 0.0
    max_normalized_rmse: float = 1.0
    absolute_mw_capacity_ratio: float = 2.0
    enable_absolute_mw_gate: bool = True
    blocking: bool = True
    window_seed: int = 0
    max_excerpt_points: int = 50
    reference_capacity_mw: float = 29.0
    # Comparability: only gate when the user site looks like the reference.
    reference_pue: float = 1.05
    max_pue_delta_for_comparable: float = 0.15
    min_scored_samples_for_gate: int = 12
    # When not comparable, still score but never block and never emit repair hints.


class MeasuredValidationResult(_StrictModel):
    """Deterministic measured-realism outcome for one candidate profile."""

    passed: bool
    blocking: bool = True
    code: str = "MEASURED_REALISM_MISMATCH"
    dataset_id: str | None = None
    reference_role: DatasetRole | str = "holdout"
    scale_ratio: float | None = None
    absolute_mw_gated: bool = False
    comparable: bool = False
    reference_only: bool = False
    realism_score: RealismScore | None = None
    series: SeriesCompareMetrics | None = None
    alignment: dict[str, Any] = Field(default_factory=dict)
    repair_hints: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    message: str = ""
    candidate_label: str | None = None
