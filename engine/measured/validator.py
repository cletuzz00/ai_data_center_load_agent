"""Measured realism validation against holdout series (deterministic, no LLM)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from agents.requirements.schema import DataCenterSpec
from engine.measured.distance import realism_distance
from engine.measured.features import extract_features
from engine.measured.loader import load_manifest, load_measured_profile, resolve_dataset_path
from engine.measured.models import (
    MeasuredDatasetManifest,
    MeasuredValidationConfig,
    MeasuredValidationResult,
)
from engine.measured.resample import align_candidate_for_scoring, resolve_score_timestep
from engine.measured.series_compare import compare_normalized_series, select_holdout_window
from engine.measured.split import chronological_split
from engine.measured.validation_config import load_measured_validation_config

_EPS = 1e-12


class MeasuredRealismValidator:
    """Score a generated profile against the measured holdout (real series + features)."""

    def __init__(
        self,
        dataset: Path | str,
        manifest: MeasuredDatasetManifest | Path | str,
        *,
        config: MeasuredValidationConfig | None = None,
        verify_hash: bool = False,
    ) -> None:
        self.config = config or load_measured_validation_config()
        self.manifest = (
            manifest
            if isinstance(manifest, MeasuredDatasetManifest)
            else load_manifest(manifest)
        )
        path = resolve_dataset_path(dataset)
        measured = load_measured_profile(
            path, manifest=self.manifest, verify_hash=verify_hash
        )
        split = chronological_split(measured, manifest=self.manifest)
        self.holdout = split.holdout
        self.train = split.train
        self.score_timestep = resolve_score_timestep(
            self.holdout,
            manifest_timestep_seconds=self.manifest.timestep_seconds,
        )
        self.holdout_features = extract_features(self.holdout)

    def validate(
        self,
        profile: pd.DataFrame | Path | str,
        *,
        spec: DataCenterSpec | None = None,
        candidate_label: str | None = None,
    ) -> MeasuredValidationResult:
        frame = (
            profile
            if isinstance(profile, pd.DataFrame)
            else load_measured_profile(profile, format="canonical_v1")
        )
        label = candidate_label or (
            str(profile) if not isinstance(profile, pd.DataFrame) else "candidate"
        )
        aligned, align_meta = align_candidate_for_scoring(frame, self.score_timestep)
        cand_feats = extract_features(aligned)

        duration = float(cand_feats.duration_seconds) or float(
            aligned["time_seconds"].iloc[-1] - aligned["time_seconds"].iloc[0]
        )
        window, win_start, win_end = select_holdout_window(
            self.holdout,
            duration_seconds=max(duration, self.score_timestep),
            timestep_seconds=self.score_timestep,
            seed=self.config.window_seed,
        )
        series = compare_normalized_series(
            aligned,
            window,
            max_excerpt_points=self.config.max_excerpt_points,
        )
        series.window_start_seconds = win_start
        series.window_end_seconds = win_end

        scale_ratio, absolute_gated = _scale_decision(spec, self.config)
        comparable = _is_comparable(spec, self.config, series.n_samples, scale_ratio)
        site_capacity = None if spec is None else spec.site_capacity_mw
        score = realism_distance(
            cand_feats,
            self.holdout_features,
            reference_role="holdout",
            candidate_label=label,
            exclude_absolute_mw=not absolute_gated,
            exclude_pue=True,  # PUE always comes from the user spec
            candidate_capacity_mw=site_capacity,
            reference_capacity_mw=self.config.reference_capacity_mw,
        )

        notes = list(score.notes)
        notes.extend(align_meta.get("notes") or [])
        if comparable:
            notes.append("site comparable to measured reference; gate may block")
        else:
            notes.append(
                "site not comparable to measured reference; score is reference-only "
                "(never blocking, no repair hints)"
            )
        if absolute_gated:
            notes.append("absolute MW components included (site near reference capacity)")
        else:
            notes.append(
                "absolute MW components excluded (site scale differs from reference)"
            )

        if comparable:
            repair_hints = _repair_hints(score, series, scale_ratio)
            passed, message = _pass_fail(self.config, score, series, gate_correlation=True)
            blocking = self.config.blocking and not passed
        else:
            repair_hints = []
            passed, message = True, "reference-only measured score (not gated)"
            blocking = False

        return MeasuredValidationResult(
            passed=passed,
            blocking=blocking,
            dataset_id=self.manifest.dataset_id,
            reference_role="holdout",
            scale_ratio=scale_ratio,
            absolute_mw_gated=absolute_gated,
            comparable=comparable,
            reference_only=not comparable,
            realism_score=score,
            series=series,
            alignment=align_meta,
            repair_hints=repair_hints,
            notes=notes,
            message=message,
            candidate_label=label,
        )


def _scale_decision(
    spec: DataCenterSpec | None,
    config: MeasuredValidationConfig,
) -> tuple[float | None, bool]:
    if not config.enable_absolute_mw_gate:
        return None, False
    site = None if spec is None else spec.site_capacity_mw
    if site is None or site <= 0:
        return None, False
    ref = max(config.reference_capacity_mw, _EPS)
    ratio = float(site) / ref
    gated = (1.0 / config.absolute_mw_capacity_ratio) <= ratio <= config.absolute_mw_capacity_ratio
    return ratio, gated


def _is_comparable(
    spec: DataCenterSpec | None,
    config: MeasuredValidationConfig,
    n_samples: int,
    scale_ratio: float | None,
) -> bool:
    if n_samples < config.min_scored_samples_for_gate:
        return False
    if scale_ratio is None:
        return False
    if not (
        (1.0 / config.absolute_mw_capacity_ratio)
        <= scale_ratio
        <= config.absolute_mw_capacity_ratio
    ):
        return False
    if spec is None or spec.pue is None:
        return False
    return abs(float(spec.pue) - float(config.reference_pue)) <= config.max_pue_delta_for_comparable


def _pass_fail(
    config: MeasuredValidationConfig,
    score,
    series,
    *,
    gate_correlation: bool,
) -> tuple[bool, str]:
    failures: list[str] = []
    if score.realism_distance > config.max_realism_distance:
        failures.append(
            f"realism_distance={score.realism_distance:.4f} "
            f"> max={config.max_realism_distance}"
        )
    if gate_correlation:
        if (
            series.pearson_correlation is not None
            and series.pearson_correlation < config.min_pearson_correlation
        ):
            failures.append(
                f"pearson={series.pearson_correlation:.4f} "
                f"< min={config.min_pearson_correlation}"
            )
        if (
            series.normalized_rmse is not None
            and series.normalized_rmse > config.max_normalized_rmse
        ):
            failures.append(
                f"normalized_rmse={series.normalized_rmse:.4f} "
                f"> max={config.max_normalized_rmse}"
            )
    if failures:
        return False, "; ".join(failures)
    return True, "measured realism within thresholds"


def _repair_hints(score, series, scale_ratio: float | None) -> list[str]:
    hints: list[str] = []
    if scale_ratio is not None and (scale_ratio < 0.5 or scale_ratio > 2.0):
        hints.append(
            f"User site_capacity is ~{scale_ratio:.2f}× reference capacity; "
            "match normalized shape/ramps, not absolute reference MW."
        )
    for comp in score.components:
        if not comp.included or comp.relative_error is None:
            continue
        if comp.relative_error < 0.35:
            continue
        if comp.name == "load_factor":
            hints.append("Adjust utilization schedule to better match measured load_factor.")
        elif "ramp" in comp.name:
            hints.append("Smooth or reshape workload ramps toward measured intensity.")
        elif comp.name == "normalized_power_histogram":
            hints.append("Change duty-cycle / utilization distribution toward measured histogram.")
        elif comp.name in {"mean_total_mw", "max_total_mw"}:
            hints.append("Scale fleet power toward the user site capacity (absolute MW gated).")
    if series.pearson_correlation is not None and series.pearson_correlation < 0.2:
        hints.append(
            "Normalized series correlation is low; reshape temporal dynamics "
            "to better track a measured holdout window."
        )
    if series.normalized_rmse is not None and series.normalized_rmse > 0.5:
        hints.append("Reduce normalized series RMSE vs the holdout window.")
    if not hints:
        hints.append("Preserve equations; only refine generative workload dynamics.")
    return hints


def load_reference_spec(path: Path | str | None = None) -> dict:
    """Load Frontier reference_spec.yaml as a plain dict."""
    import yaml

    from shared.paths import repo_root

    ref = Path(path) if path is not None else (
        repo_root() / "datasets" / "frontier" / "reference_spec.yaml"
    )
    raw = yaml.safe_load(ref.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid reference_spec: {ref}")
    return raw


def derive_train_fields(
    dataset: Path | str,
    manifest: MeasuredDatasetManifest | Path | str,
    *,
    reference_path: Path | str | None = None,
) -> dict:
    """Refresh train_derived block in reference_spec.yaml from train features."""
    import yaml

    from shared.paths import repo_root

    validator = MeasuredRealismValidator(dataset, manifest)
    feats = extract_features(validator.train)
    ref_path = Path(reference_path) if reference_path is not None else (
        repo_root() / "datasets" / "frontier" / "reference_spec.yaml"
    )
    raw = load_reference_spec(ref_path)
    raw["train_derived"] = {
        "mean_total_mw": feats.mean_total_mw,
        "max_total_mw": feats.max_total_mw,
        "mean_it_mw": feats.mean_it_mw,
        "max_it_mw": feats.peak_it_mw,
        "mean_auxiliary_mw": feats.mean_auxiliary_mw,
        "mean_pue_observed": feats.mean_pue_observed,
        "load_factor": feats.load_factor,
        "n_samples_train": feats.n_samples,
    }
    ref_path.write_text(
        yaml.safe_dump(raw, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return raw["train_derived"]
