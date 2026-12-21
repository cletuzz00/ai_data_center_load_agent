"""Always-on multi-dataset measured library (soft guide, never hard-blocking)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from agents.requirements.schema import DataCenterSpec
from engine.measured.distance import realism_distance
from engine.measured.features import extract_features
from engine.measured.library_config import load_measured_library_config
from engine.measured.loader import load_manifest, load_measured_profile, resolve_dataset_path
from engine.measured.models import (
    MeasuredLibraryConfig,
    MeasuredValidationResult,
    PeerScore,
    ProfileFeatures,
    RegistryEntry,
)
from engine.measured.resample import align_candidate_for_scoring, resolve_score_timestep
from engine.measured.series_compare import compare_normalized_series, select_holdout_window
from engine.measured.split import chronological_split
from engine.measured.validator import _repair_hints
from shared.paths import repo_root

_EPS = 1e-12


@dataclass
class _PeerCache:
    entry: RegistryEntry
    holdout: pd.DataFrame
    holdout_features: ProfileFeatures
    score_timestep: float


class MeasuredLibrary:
    """Score candidates against metadata-matched measured peers (soft only)."""

    def __init__(
        self,
        *,
        config: MeasuredLibraryConfig | None = None,
        registry_path: Path | str | None = None,
    ) -> None:
        self.config = config or load_measured_library_config()
        path = (
            Path(registry_path)
            if registry_path is not None
            else repo_root() / self.config.registry_path
        )
        self.entries = load_registry(path)
        self._cache: dict[str, _PeerCache] = {}

    def validate(
        self,
        profile: pd.DataFrame | Path | str,
        *,
        spec: DataCenterSpec | None = None,
        candidate_label: str | None = None,
    ) -> MeasuredValidationResult:
        """Always returns soft_guide result: blocking=False, passed=True."""
        frame = (
            profile
            if isinstance(profile, pd.DataFrame)
            else load_measured_profile(profile, format="canonical_v1")
        )
        label = candidate_label or (
            str(profile) if not isinstance(profile, pd.DataFrame) else "candidate"
        )
        ranked = rank_peers(self.entries, spec, self.config)
        selected = select_peers(ranked, self.config)

        peer_scores: list[PeerScore] = []
        best_id: str | None = None
        best_distance: float | None = None
        best_score = None
        best_series = None
        best_scale: float | None = None
        notes: list[str] = [
            "measured library soft guide (never blocking)",
        ]

        for entry, similarity in selected:
            try:
                cache = self._ensure_peer(entry)
            except Exception as exc:  # noqa: BLE001
                peer_scores.append(
                    PeerScore(
                        dataset_id=entry.dataset_id,
                        similarity=similarity,
                        shape_only=entry.shape_only,
                        peer_kind=entry.peer_kind,
                        selected=True,
                        notes=[f"load failed: {exc}"],
                    )
                )
                continue

            scale_ratio = _scale_ratio(spec, entry.site_capacity_mw)
            exclude_abs = (
                entry.shape_only
                or entry.peer_kind in {"shape", "partial"}
                or not _absolute_mw_ok(scale_ratio, self.config.absolute_mw_capacity_ratio)
            )
            try:
                aligned, align_meta = align_candidate_for_scoring(
                    frame, cache.score_timestep
                )
                cand_feats = extract_features(aligned)
                duration = float(cand_feats.duration_seconds) or float(
                    aligned["time_seconds"].iloc[-1] - aligned["time_seconds"].iloc[0]
                )
                window, win_start, win_end = select_holdout_window(
                    cache.holdout,
                    duration_seconds=max(duration, cache.score_timestep),
                    timestep_seconds=cache.score_timestep,
                    seed=self.config.window_seed,
                )
                series = compare_normalized_series(
                    aligned,
                    window,
                    max_excerpt_points=self.config.max_excerpt_points,
                )
                series.window_start_seconds = win_start
                series.window_end_seconds = win_end
                score = realism_distance(
                    cand_feats,
                    cache.holdout_features,
                    reference_role="holdout",
                    candidate_label=label,
                    exclude_absolute_mw=exclude_abs,
                    exclude_pue=True,
                    candidate_capacity_mw=(
                        None if spec is None else spec.site_capacity_mw
                    ),
                    reference_capacity_mw=entry.site_capacity_mw,
                )
                distance = float(score.realism_distance)
                peer_notes = list(score.notes) + list(align_meta.get("notes") or [])
                if exclude_abs:
                    peer_notes.append("absolute MW excluded for this peer")
                peer_scores.append(
                    PeerScore(
                        dataset_id=entry.dataset_id,
                        similarity=similarity,
                        realism_distance=distance,
                        shape_only=entry.shape_only or exclude_abs,
                        peer_kind=entry.peer_kind,
                        selected=True,
                        notes=peer_notes[:8],
                    )
                )
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best_id = entry.dataset_id
                    best_score = score
                    best_series = series
                    best_scale = scale_ratio
            except Exception as exc:  # noqa: BLE001
                peer_scores.append(
                    PeerScore(
                        dataset_id=entry.dataset_id,
                        similarity=similarity,
                        shape_only=entry.shape_only,
                        peer_kind=entry.peer_kind,
                        selected=True,
                        notes=[f"score failed: {exc}"],
                    )
                )

        # Record non-selected ranked peers for transparency.
        selected_ids = {p.dataset_id for p in peer_scores}
        for entry, similarity in ranked:
            if entry.dataset_id in selected_ids:
                continue
            peer_scores.append(
                PeerScore(
                    dataset_id=entry.dataset_id,
                    similarity=similarity,
                    shape_only=entry.shape_only,
                    peer_kind=entry.peer_kind,
                    selected=False,
                )
            )

        repair_hints: list[str] = []
        if (
            best_score is not None
            and best_series is not None
            and best_distance is not None
            and best_distance > self.config.hint_distance_threshold
        ):
            repair_hints = [
                f"[soft measured peer={best_id}] " + hint
                for hint in _repair_hints(best_score, best_series, best_scale)[:5]
            ]
            notes.append(
                f"best peer distance {best_distance:.4f} above hint threshold "
                f"{self.config.hint_distance_threshold}"
            )
        elif best_id is not None:
            notes.append(
                f"best peer={best_id} distance="
                f"{None if best_distance is None else round(best_distance, 4)}"
            )

        message = (
            f"soft guide vs {len([p for p in peer_scores if p.selected])} peers; "
            f"best={best_id}"
        )
        return MeasuredValidationResult(
            passed=True,
            blocking=False,
            code="MEASURED_LIBRARY_SOFT_GUIDE",
            dataset_id=best_id,
            reference_role="holdout",
            scale_ratio=best_scale,
            absolute_mw_gated=False,
            comparable=False,
            reference_only=True,
            soft_guide=True,
            realism_score=best_score,
            series=best_series,
            repair_hints=repair_hints,
            notes=notes,
            message=message,
            candidate_label=label,
            best_peer_id=best_id,
            measured_best_distance=best_distance,
            peers=peer_scores,
        )

    def _ensure_peer(self, entry: RegistryEntry) -> _PeerCache:
        if entry.dataset_id in self._cache:
            return self._cache[entry.dataset_id]
        root = repo_root()
        manifest_path = root / entry.manifest
        if not manifest_path.is_file():
            manifest_path = Path(entry.manifest)
        manifest = load_manifest(manifest_path)
        dataset_path = resolve_dataset_path(manifest.source_csv, base=root)
        measured = load_measured_profile(dataset_path, manifest=manifest)
        split = chronological_split(measured, manifest=manifest)
        holdout = split.holdout
        score_timestep = resolve_score_timestep(
            holdout, manifest_timestep_seconds=manifest.timestep_seconds
        )
        cache = _PeerCache(
            entry=entry,
            holdout=holdout,
            holdout_features=extract_features(holdout),
            score_timestep=score_timestep,
        )
        self._cache[entry.dataset_id] = cache
        return cache


def load_registry(path: Path | str) -> list[RegistryEntry]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or "datasets" not in raw:
        raise ValueError(f"invalid measured registry: {path}")
    entries: list[RegistryEntry] = []
    for item in raw["datasets"]:
        entry = RegistryEntry.model_validate(item)
        if entry.enabled:
            entries.append(entry)
    return entries


def peer_similarity(
    entry: RegistryEntry,
    spec: DataCenterSpec | None,
    config: MeasuredLibraryConfig,
) -> float:
    """Higher is better metadata match in [0, ~2+]."""
    if spec is None:
        return 0.5 * float(entry.weight)

    score = 0.0
    site = spec.site_capacity_mw
    if (
        site is not None
        and site > 0
        and entry.site_capacity_mw is not None
        and entry.site_capacity_mw > 0
    ):
        log_ratio = abs(math.log(float(site) / float(entry.site_capacity_mw)))
        # 0 log-ratio -> 1.0; decays toward 0.
        capacity_sim = 1.0 / (1.0 + log_ratio)
        score += config.capacity_log_weight * capacity_sim
    elif entry.shape_only or entry.peer_kind in {"shape", "partial"}:
        score += 0.35 * config.capacity_log_weight

    if (
        spec.pue is not None
        and entry.reference_pue is not None
        and entry.reference_pue > 0
    ):
        pue_delta = abs(float(spec.pue) - float(entry.reference_pue))
        pue_sim = max(0.0, 1.0 - pue_delta / 0.5)
        score += config.pue_weight * pue_sim

    tags = set(entry.workload_tags)
    if spec.workload_type:
        tags_hit = 1.0 if spec.workload_type in tags else 0.0
        # Also accept coarse family tags.
        if spec.workload_type == "training" and "hpc_facility" in tags:
            tags_hit = max(tags_hit, 0.6)
        if spec.workload_type == "inference" and (
            "campus_cluster" in tags or "cloud_pdu_util" in tags
        ):
            tags_hit = max(tags_hit, 0.6)
        score += config.workload_tag_weight * tags_hit

    return float(score * float(entry.weight))


def rank_peers(
    entries: list[RegistryEntry],
    spec: DataCenterSpec | None,
    config: MeasuredLibraryConfig,
) -> list[tuple[RegistryEntry, float]]:
    ranked = [(e, peer_similarity(e, spec, config)) for e in entries]
    ranked.sort(key=lambda item: (-item[1], item[0].dataset_id))
    return ranked


def select_peers(
    ranked: list[tuple[RegistryEntry, float]],
    config: MeasuredLibraryConfig,
) -> list[tuple[RegistryEntry, float]]:
    selected: list[tuple[RegistryEntry, float]] = []
    for entry, sim in ranked:
        if len(selected) >= config.max_peers:
            break
        if sim < config.min_similarity and not (
            config.always_include_shape_peers
            and entry.peer_kind in {"shape", "partial"}
            and len(selected) < 2
        ):
            continue
        selected.append((entry, sim))

    if not selected and ranked:
        # Always score at least the top metadata match.
        selected = [ranked[0]]

    if config.always_include_shape_peers:
        have_shape = any(
            e.peer_kind in {"shape", "partial"} for e, _ in selected
        )
        if not have_shape:
            for entry, sim in ranked:
                if entry.peer_kind in {"shape", "partial"}:
                    if len(selected) >= config.max_peers:
                        # Replace lowest-similarity non-shape if needed.
                        selected.sort(key=lambda item: item[1])
                        selected[0] = (entry, sim)
                        selected.sort(key=lambda item: -item[1])
                    else:
                        selected.append((entry, sim))
                    break
    return selected


def _scale_ratio(
    spec: DataCenterSpec | None, reference_capacity_mw: float | None
) -> float | None:
    if spec is None or spec.site_capacity_mw is None or spec.site_capacity_mw <= 0:
        return None
    if reference_capacity_mw is None or reference_capacity_mw <= 0:
        return None
    return float(spec.site_capacity_mw) / float(reference_capacity_mw)


def _absolute_mw_ok(scale_ratio: float | None, capacity_ratio: float) -> bool:
    if scale_ratio is None:
        return False
    return (1.0 / capacity_ratio) <= scale_ratio <= capacity_ratio
